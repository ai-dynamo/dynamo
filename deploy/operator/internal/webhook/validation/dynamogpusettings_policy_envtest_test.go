/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package validation_test

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	admissionregistrationv1 "k8s.io/api/admissionregistration/v1"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/wait"
	utilyaml "k8s.io/apimachinery/pkg/util/yaml"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"sigs.k8s.io/controller-runtime/pkg/client"
	sigsyaml "sigs.k8s.io/yaml"
)

const (
	// gpuSettingsPolicyFile is the policy that the power-agent chart installs.
	gpuSettingsPolicyFile   = "../../../../helm/charts/power-agent/files/gpu-settings-admission-policy.yaml"
	gpuSettingsPolicyDenied = "only a writer that may use the power controller name"
	controllerAName         = "power.example.com"
	controllerBName         = "power.other.com"
)

type gpuSettingsPolicyStep struct {
	name       string
	actor      string
	verb       string
	object     string
	controller string
	wantDenied bool
}

// TestDynamoGPUSettingsAdmissionPolicy runs the power-agent chart's admission policy on a real
// API server, which authorizes with RBAC. A writer may create, update and delete settings only
// under a controller name it may use; wildcard holders may still update and delete, and any
// delete passes while the namespace is being deleted.
func TestDynamoGPUSettingsAdmissionPolicy(t *testing.T) {
	env := admissionEnv.ForTest(t)
	ctx := t.Context()
	admin := env.Client()
	namespace := env.Namespace()
	terminating := namespace + "-terminating"

	t.Log("Create a second namespace that the test deletes while it still holds settings")
	if err := admin.Create(ctx, &corev1.Namespace{Name: terminating}); err != nil {
		t.Fatalf("create namespace %s: %v", terminating, err)
	}
	t.Cleanup(func() { finalizeNamespace(t, env, terminating) })

	t.Log("Grant controllers A and B write access to settings in both namespaces, and each the use of its own name")
	for _, ns := range []string{namespace, terminating} {
		grantGPUSettingsWriter(t, admin, ns, "controller-a", controllerAName)
		grantGPUSettingsWriter(t, admin, ns, "controller-b", controllerBName)
	}

	t.Log("Grant a user wildcard update and delete, the rights the garbage collector holds")
	wildcardUser := namespace + "-wildcard"
	grantWildcardUpdateDelete(t, admin, wildcardUser)

	t.Log("Install the chart's policy, bound to this test's two namespaces only")
	installGPUSettingsPolicy(t, admin, namespace, []string{namespace, terminating})
	userA, groupsA := serviceAccountIdentity("controller-a")
	userB, groupsB := serviceAccountIdentity("controller-b")
	actors := map[string]client.Client{
		"controller-a": impersonatedClient(t, env, userA, groupsA...),
		"controller-b": impersonatedClient(t, env, userB, groupsB...),
		"wildcard":     impersonatedClient(t, env, wildcardUser, "system:authenticated"),
	}
	waitForGPUSettingsPolicy(t, actors["controller-b"], namespace)

	steps := []gpuSettingsPolicyStep{
		{name: "controller A creates settings under its own name", actor: "controller-a", verb: "create", object: "a", controller: controllerAName},
		{name: "controller B cannot create settings under A's name", actor: "controller-b", verb: "create", object: "b-as-a", controller: controllerAName, wantDenied: true},
		{name: "controller B creates settings under its own name", actor: "controller-b", verb: "create", object: "b", controller: controllerBName},
		{name: "controller B cannot edit A's settings", actor: "controller-b", verb: "update", object: "a", wantDenied: true},
		{name: "controller A edits its own settings", actor: "controller-a", verb: "update", object: "a"},
		{name: "controller B cannot delete A's settings", actor: "controller-b", verb: "delete", object: "a", wantDenied: true},
		{name: "a wildcard holder edits B's settings", actor: "wildcard", verb: "update", object: "b"},
		{name: "a wildcard holder deletes B's settings", actor: "wildcard", verb: "delete", object: "b"},
		{name: "controller A deletes its own settings", actor: "controller-a", verb: "delete", object: "a"},
	}
	for _, step := range steps {
		t.Logf("Step: %s", step.name)
		runGPUSettingsPolicyStep(t, actors[step.actor], namespace, step)
	}

	t.Log("Controller A creates settings in the second namespace, and B may not delete them yet")
	runGPUSettingsPolicyStep(t, actors["controller-a"], terminating, gpuSettingsPolicyStep{
		name: "controller A creates settings", verb: "create", object: "a", controller: controllerAName,
	})
	runGPUSettingsPolicyStep(t, actors["controller-b"], terminating, gpuSettingsPolicyStep{
		name: "controller B cannot delete A's settings", verb: "delete", object: "a", wantDenied: true,
	})

	t.Log("Delete the second namespace; envtest runs no namespace controller, so it stays terminating")
	if err := admin.Delete(ctx, &corev1.Namespace{Name: terminating}); err != nil {
		t.Fatalf("delete namespace %s: %v", terminating, err)
	}
	waitForNamespaceTerminating(t, admin, terminating)

	t.Log("Any delete passes while the namespace is being deleted")
	runGPUSettingsPolicyStep(t, actors["controller-b"], terminating, gpuSettingsPolicyStep{
		name: "controller B deletes A's settings in a terminating namespace", verb: "delete", object: "a",
	})
}

// runGPUSettingsPolicyStep performs one write as the given actor and checks whether the policy refused it.
func runGPUSettingsPolicyStep(t *testing.T, actor client.Client, namespace string, step gpuSettingsPolicyStep) {
	t.Helper()
	ctx := t.Context()
	key := client.ObjectKey{Namespace: namespace, Name: step.object}

	var err error
	switch step.verb {
	case "create":
		settings := gpuSettingsForAdmission()
		settings.Name, settings.Namespace = step.object, namespace
		settings.Spec.Controller = step.controller
		err = actor.Create(ctx, settings)
	case "update":
		settings := &nvidiacomv1alpha1.DynamoGPUSettings{}
		if getErr := actor.Get(ctx, key, settings); getErr != nil {
			t.Fatalf("%s: get %s: %v", step.name, key, getErr)
		}
		settings.Spec.DecisionNumber++
		err = actor.Update(ctx, settings)
	case "delete":
		err = actor.Delete(ctx, &nvidiacomv1alpha1.DynamoGPUSettings{Namespace: namespace, Name: step.object})
	default:
		t.Fatalf("%s: unknown verb %q", step.name, step.verb)
	}

	if step.wantDenied {
		if err == nil || !apierrors.IsForbidden(err) || !strings.Contains(err.Error(), gpuSettingsPolicyDenied) {
			t.Fatalf("%s: error = %v, want the policy's Forbidden refusal", step.name, err)
		}
		return
	}
	if err != nil {
		t.Fatalf("%s: error = %v, want success", step.name, err)
	}
}

// installGPUSettingsPolicy creates the chart's policy and binding under names unique to this
// test, with the binding limited to the given namespaces, and removes both at cleanup.
func installGPUSettingsPolicy(t *testing.T, admin client.Client, suffix string, namespaces []string) {
	t.Helper()
	policy, binding := loadGPUSettingsPolicy(t)
	policy.Name = policy.Name + "-" + suffix
	binding.Name = binding.Name + "-" + suffix
	binding.Spec.PolicyName = policy.Name
	binding.Spec.MatchResources = &admissionregistrationv1.MatchResources{
		NamespaceSelector: &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{
			Key: corev1.LabelMetadataName, Operator: metav1.LabelSelectorOpIn, Values: namespaces,
		}}},
	}

	for _, object := range []client.Object{policy, binding} {
		if err := admin.Create(t.Context(), object); err != nil {
			t.Fatalf("create %T %s: %v", object, object.GetName(), err)
		}
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		for _, object := range []client.Object{binding, policy} {
			if err := client.IgnoreNotFound(admin.Delete(ctx, object)); err != nil {
				t.Errorf("delete %T %s: %v", object, object.GetName(), err)
			}
		}
	})
}

// loadGPUSettingsPolicy decodes the chart's policy file strictly into its two objects.
func loadGPUSettingsPolicy(t *testing.T) (*admissionregistrationv1.ValidatingAdmissionPolicy, *admissionregistrationv1.ValidatingAdmissionPolicyBinding) {
	t.Helper()
	content, err := os.ReadFile(filepath.FromSlash(gpuSettingsPolicyFile))
	if err != nil {
		t.Fatalf("read policy file: %v", err)
	}
	reader := utilyaml.NewYAMLReader(bufio.NewReader(bytes.NewReader(content)))

	var (
		policy  *admissionregistrationv1.ValidatingAdmissionPolicy
		binding *admissionregistrationv1.ValidatingAdmissionPolicyBinding
	)
	for {
		document, readErr := reader.Read()
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			t.Fatalf("read policy document: %v", readErr)
		}
		var typeMeta metav1.TypeMeta
		if err := sigsyaml.Unmarshal(document, &typeMeta); err != nil {
			t.Fatalf("read policy document kind: %v", err)
		}
		switch typeMeta.Kind {
		case "ValidatingAdmissionPolicy":
			policy = &admissionregistrationv1.ValidatingAdmissionPolicy{}
			err = sigsyaml.UnmarshalStrict(document, policy)
		case "ValidatingAdmissionPolicyBinding":
			binding = &admissionregistrationv1.ValidatingAdmissionPolicyBinding{}
			err = sigsyaml.UnmarshalStrict(document, binding)
		default:
			t.Fatalf("policy file has unexpected kind %q", typeMeta.Kind)
		}
		if err != nil {
			t.Fatalf("decode %s strictly: %v", typeMeta.Kind, err)
		}
	}
	if policy == nil || binding == nil {
		t.Fatalf("policy file must hold one policy and one binding; policy=%v binding=%v", policy != nil, binding != nil)
	}
	return policy, binding
}

// grantGPUSettingsWriter lets a controller's ServiceAccount write settings in a namespace and use one controller name there.
func grantGPUSettingsWriter(t *testing.T, admin client.Client, namespace, account, controllerName string) {
	t.Helper()
	role := &rbacv1.Role{
		Name: account + "-gpu-settings", Namespace: namespace,
		Rules: []rbacv1.PolicyRule{
			{APIGroups: []string{"nvidia.com"}, Resources: []string{"dynamogpusettings"}, Verbs: []string{"get", "list", "watch", "create", "update", "patch", "delete"}},
			{APIGroups: []string{"nvidia.com"}, Resources: []string{"dynamopowercontrollers"}, ResourceNames: []string{controllerName}, Verbs: []string{"use"}},
		},
	}
	binding := &rbacv1.RoleBinding{
		Name: role.Name, Namespace: namespace,
		RoleRef:  rbacv1.RoleRef{APIGroup: rbacv1.GroupName, Kind: "Role", Name: role.Name},
		Subjects: []rbacv1.Subject{{Kind: rbacv1.ServiceAccountKind, Name: account, Namespace: "power-system"}},
	}
	for _, object := range []client.Object{role, binding} {
		if err := admin.Create(t.Context(), object); err != nil {
			t.Fatalf("create %T %s/%s: %v", object, namespace, object.GetName(), err)
		}
	}
}

// grantWildcardUpdateDelete gives a user the wildcard rights that the garbage collector holds, and removes them at cleanup.
func grantWildcardUpdateDelete(t *testing.T, admin client.Client, user string) {
	t.Helper()
	role := &rbacv1.ClusterRole{
		Name: user,
		Rules: []rbacv1.PolicyRule{{
			APIGroups: []string{"*"}, Resources: []string{"*"},
			Verbs: []string{"get", "list", "watch", "patch", "update", "delete"},
		}},
	}
	binding := &rbacv1.ClusterRoleBinding{
		Name:     user,
		RoleRef:  rbacv1.RoleRef{APIGroup: rbacv1.GroupName, Kind: "ClusterRole", Name: role.Name},
		Subjects: []rbacv1.Subject{{Kind: rbacv1.UserKind, APIGroup: rbacv1.GroupName, Name: user}},
	}
	for _, object := range []client.Object{role, binding} {
		if err := admin.Create(t.Context(), object); err != nil {
			t.Fatalf("create %T %s: %v", object, object.GetName(), err)
		}
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		for _, object := range []client.Object{binding, role} {
			if err := client.IgnoreNotFound(admin.Delete(ctx, object)); err != nil {
				t.Errorf("delete %T %s: %v", object, object.GetName(), err)
			}
		}
	})
}

// serviceAccountIdentity returns the user name and groups that the API server gives a ServiceAccount in power-system.
func serviceAccountIdentity(account string) (string, []string) {
	return "system:serviceaccount:power-system:" + account,
		[]string{"system:serviceaccounts", "system:serviceaccounts:power-system", "system:authenticated"}
}

// impersonatedClient returns a client that acts as the given user with the given groups.
func impersonatedClient(t *testing.T, env *operatorenv.TestEnv, user string, groups ...string) client.Client {
	t.Helper()
	config := rest.CopyConfig(env.RESTConfig())
	config.Impersonate = rest.ImpersonationConfig{UserName: user, Groups: groups}
	impersonated, err := client.New(config, client.Options{Scheme: env.Client().Scheme()})
	if err != nil {
		t.Fatalf("create client for %s: %v", user, err)
	}
	return impersonated
}

// waitForGPUSettingsPolicy polls with dry-run creates until the API server enforces the new policy.
func waitForGPUSettingsPolicy(t *testing.T, outsider client.Client, namespace string) {
	t.Helper()
	err := wait.PollUntilContextTimeout(t.Context(), 200*time.Millisecond, 30*time.Second, true, func(ctx context.Context) (bool, error) {
		probe := gpuSettingsForAdmission()
		probe.Name, probe.Namespace = "policy-probe", namespace
		probe.Spec.Controller = controllerAName
		err := outsider.Create(ctx, probe, client.DryRunAll)
		return err != nil && strings.Contains(err.Error(), gpuSettingsPolicyDenied), nil
	})
	if err != nil {
		t.Fatalf("wait for the admission policy to take effect: %v", err)
	}
}

// waitForNamespaceTerminating waits until the API server marks the namespace as being deleted.
func waitForNamespaceTerminating(t *testing.T, admin client.Client, name string) {
	t.Helper()
	err := wait.PollUntilContextTimeout(t.Context(), 100*time.Millisecond, 10*time.Second, true, func(ctx context.Context) (bool, error) {
		namespace := &corev1.Namespace{}
		if err := admin.Get(ctx, client.ObjectKey{Name: name}, namespace); err != nil {
			return false, err
		}
		return namespace.DeletionTimestamp != nil, nil
	})
	if err != nil {
		t.Fatalf("wait for namespace %s to terminate: %v", name, err)
	}
}

// finalizeNamespace finishes deleting a namespace that envtest, which runs no namespace controller, leaves terminating.
func finalizeNamespace(t *testing.T, env *operatorenv.TestEnv, name string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	clientset, err := kubernetes.NewForConfig(env.RESTConfig())
	if err != nil {
		t.Errorf("create clientset: %v", err)
		return
	}
	namespace, err := clientset.CoreV1().Namespaces().Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return
	}
	if err != nil {
		t.Errorf("get namespace %s: %v", name, err)
		return
	}
	if namespace.DeletionTimestamp == nil {
		if err := clientset.CoreV1().Namespaces().Delete(ctx, name, metav1.DeleteOptions{}); err != nil {
			t.Errorf("delete namespace %s: %v", name, err)
			return
		}
		if namespace, err = clientset.CoreV1().Namespaces().Get(ctx, name, metav1.GetOptions{}); err != nil {
			t.Errorf("get namespace %s: %v", name, err)
			return
		}
	}
	namespace.Spec.Finalizers = nil
	if _, err := clientset.CoreV1().Namespaces().Finalize(ctx, namespace, metav1.UpdateOptions{}); err != nil && !apierrors.IsNotFound(err) {
		t.Errorf("finalize namespace %s: %v", name, err)
	}
}
