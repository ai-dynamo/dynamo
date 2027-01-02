/*
 * SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dra

import (
	"fmt"

	"github.com/google/cel-go/common"
	"github.com/google/cel-go/common/ast"
	"github.com/google/cel-go/common/operators"
	"github.com/google/cel-go/parser"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/util/sets"
)

// A filter represents either the permitted drivers or their complement.
// Unknown expressions impose no restriction on the possible drivers.
type driverFilter struct {
	names sets.Set[string]
	only  bool
}

func (a driverFilter) and(b driverFilter) driverFilter {
	switch {
	case a.only && b.only:
		return driverFilter{a.names.Intersection(b.names), true}
	case a.only:
		return driverFilter{a.names.Difference(b.names), true}
	case b.only:
		return driverFilter{b.names.Difference(a.names), true}
	default:
		return driverFilter{names: a.names.Union(b.names)}
	}
}

func (a driverFilter) inverse() driverFilter { a.only = !a.only; return a }

const driverFieldName = "driver"

func deviceField(e ast.Expr, field string) bool {
	if e.Kind() != ast.SelectKind || e.AsSelect().FieldName() != field {
		return false
	}
	obj := e.AsSelect().Operand()
	return obj.Kind() == ast.IdentKind && obj.AsIdent() == "device"
}

// An unresolved test can use a driver through a device alias. Access through
// device.attributes or device.capacity alone cannot reference the driver.
func mayUseDriver(expr ast.Expr) bool {
	uses := 0
	ast.PreOrderVisit(expr, ast.NewExprVisitor(func(e ast.Expr) {
		if e.Kind() == ast.IdentKind && e.AsIdent() == "device" {
			uses++
		}
		if deviceField(e, "attributes") || deviceField(e, "capacity") {
			uses--
		}
	}))
	return uses > 0
}

func driverConstraints(expr ast.Expr, negate bool, unresolved *bool) driverFilter {
	if expr.Kind() == ast.LiteralKind {
		if value, ok := expr.AsLiteral().Value().(bool); ok && value == negate {
			return driverFilter{only: true}
		}
		return driverFilter{}
	}
	unknown := func() driverFilter { *unresolved = *unresolved || mayUseDriver(expr); return driverFilter{} }
	if expr.Kind() != ast.CallKind {
		return unknown()
	}
	op, args := expr.AsCall().FunctionName(), expr.AsCall().Args()
	if op == operators.LogicalNot && len(args) == 1 {
		return driverConstraints(args[0], !negate, unresolved)
	}
	if op == operators.Conditional && len(args) == 3 {
		if value, ok := literalBool(args[2]); ok && value == negate {
			return driverConstraints(args[0], false, unresolved).and(driverConstraints(args[1], negate, unresolved))
		}
		if value, ok := literalBool(args[1]); ok && value == negate {
			return driverConstraints(args[0], true, unresolved).and(driverConstraints(args[2], negate, unresolved))
		}
	}
	if len(args) != 2 {
		return unknown()
	}
	switch op {
	case operators.LogicalAnd, operators.LogicalOr:
		a, b := driverConstraints(args[0], negate, unresolved), driverConstraints(args[1], negate, unresolved)
		if (op == operators.LogicalAnd) != negate {
			return a.and(b)
		}
		return a.inverse().and(b.inverse()).inverse()
	case operators.In:
		if deviceField(args[0], driverFieldName) && args[1].Kind() == ast.ListKind {
			names := sets.New[string]()
			for _, item := range args[1].AsList().Elements() {
				if item.Kind() != ast.LiteralKind {
					return unknown()
				}
				name, ok := item.AsLiteral().Value().(string)
				if !ok {
					return unknown()
				}
				names.Insert(name)
			}
			return driverFilter{names, !negate}
		}
	case operators.Equals, operators.NotEquals:
		for i, field := range args {
			literal := args[1-i]
			if deviceField(field, driverFieldName) && literal.Kind() == ast.LiteralKind {
				if name, ok := literal.AsLiteral().Value().(string); ok {
					return driverFilter{sets.New(name), (op == operators.Equals) != negate}
				}
			}
		}
	}
	return unknown()
}

func literalBool(e ast.Expr) (bool, bool) {
	if e.Kind() != ast.LiteralKind {
		return false, false
	}
	b, ok := e.AsLiteral().Value().(bool)
	return b, ok
}

func classifyLPXDeviceRequest(deviceClass *resourcev1.DeviceClass, requestSelectors []resourcev1.DeviceSelector) (bool, bool, error) {
	// Kubernetes requires both DeviceClass and request selectors to match.
	selectors := make([]resourcev1.DeviceSelector, 0, len(deviceClass.Spec.Selectors)+len(requestSelectors))
	selectors = append(selectors, deviceClass.Spec.Selectors...)
	selectors = append(selectors, requestSelectors...)
	p, err := parser.NewParser(parser.EnableOptionalSyntax(true))
	if err != nil {
		return false, false, err
	}
	var filter driverFilter
	var usesDriver bool
	for _, selector := range selectors {
		if selector.CEL == nil {
			continue
		}
		tree, issues := p.Parse(common.NewTextSource(selector.CEL.Expression))
		if len(issues.GetErrors()) > 0 {
			return false, false, nil
		}
		filter = filter.and(driverConstraints(tree.Expr(), false, &usesDriver))
	}
	if filter.only {
		names := filter.names
		if len(names) == 0 {
			return false, false, fmt.Errorf("DeviceClass %q and its request selectors require different drivers or constrain device.driver to both GPU and non-GPU drivers", deviceClass.Name)
		}
		gpu := 0
		for name := range names {
			if looksLikeGPUIdentifier(name) {
				gpu++
			}
		}
		return gpu == len(names), gpu == 0 || gpu == len(names), nil
	}
	if usesDriver {
		return false, false, nil
	}
	if deviceClass.Spec.ExtendedResourceName != nil {
		gpu := isGPUResourceName(corev1.ResourceName(*deviceClass.Spec.ExtendedResourceName))
		if gpu {
			for driver := range filter.names {
				if looksLikeGPUIdentifier(driver) {
					return false, false, nil
				}
			}
		}
		return gpu, true, nil
	}
	// Keep canonical GPU class names working only when the class has no selectors.
	// A present but unsupported class or request selector must remain unclassified
	// instead of being overridden by a suggestive class name.
	if len(selectors) == 0 && looksLikeGPUIdentifier(deviceClass.Name) {
		return true, true, nil
	}
	return false, false, nil
}
