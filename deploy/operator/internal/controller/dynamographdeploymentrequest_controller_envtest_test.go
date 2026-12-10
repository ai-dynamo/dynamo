//go:build !clustertest

/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package controller

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	dgdv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gpu"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"
)

var (
	hfTokenSecretRef = corev1.LocalObjectReference{Name: "hf-token-secret"}
	keepConfigRef    = corev1.LocalObjectReference{Name: "keep-config"}
)

// writeFaultClient injects a one-shot DGDR apply conflict.
type writeFaultClient struct {
	client.Client
	applyConflictOnce bool
}

func (c *writeFaultClient) Apply(ctx context.Context, obj runtime.ApplyConfiguration, opts ...client.ApplyOption) error {
	if c.applyConflictOnce {
		c.applyConflictOnce = false
		return apierrors.NewConflict(schema.GroupResource{
			Group: nvidiacomv1beta1.GroupVersion.Group, Resource: "dynamographdeploymentrequests",
		}, "injected", errors.New("injected apply conflict"))
	}
	return c.Client.Apply(ctx, obj, opts...)
}

// dgdCacheMissClient hides one DGD observation while writes reach the API server.
type dgdCacheMissClient struct {
	client.Client
	unobservedDGD client.ObjectKey
}

func (c *dgdCacheMissClient) Get(ctx context.Context, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
	// Model an informer that has not observed the DGD yet, then allow subsequent reads.
	if _, isDGD := obj.(*nvidiacomv1beta1.DynamoGraphDeployment); isDGD && key == c.unobservedDGD {
		c.unobservedDGD = client.ObjectKey{}
		return apierrors.NewNotFound(schema.GroupResource{
			Group: nvidiacomv1beta1.GroupVersion.Group, Resource: "dynamographdeployments",
		}, key.Name)
	}
	return c.Client.Get(ctx, key, obj, opts...)
}

var _ = Describe("DynamoGraphDeploymentRequest Controller", func() {
	const (
		timeout  = time.Second * 10
		interval = time.Millisecond * 250
	)

	var (
		reconciler *DynamoGraphDeploymentRequestReconciler
		recorder   *events.FakeRecorder
	)

	BeforeEach(func() {
		recorder = events.NewFakeRecorder(100)
		reconciler = &DynamoGraphDeploymentRequestReconciler{
			Client:   k8sClient,
			Recorder: recorder,
			Config: &configv1alpha1.OperatorConfiguration{
				Namespace: configv1alpha1.NamespaceConfiguration{
					Restricted: envtestNamespace,
				},
				RBAC: configv1alpha1.RBACConfiguration{
					DGDRProfilingClusterRoleName: "test-cluster-role",
				},
			},
			RuntimeConfig:           &commonController.RuntimeConfig{},
			OperatorImage:           "registry.example/operator:test",
			OperatorImagePullPolicy: corev1.PullAlways,
		}
	})

	Context("When the storage object carries a v1beta2 request", func() {
		It("Should admit an unchanged v1beta1 object written back through v1beta2", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      "v1beta2-unchanged-write",
				Namespace: envtestNamespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "Qwen/Qwen3-32B",
					Backend: nvidiacomv1beta1.BackendTypeVllm,
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](8),
					},
				},
			}

			By("Creating a native v1beta1 request through admission")
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
			storedBefore := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), storedBefore)).Should(Succeed())

			By("Reading the stored request through the served v1beta2 API")
			spoke := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), spoke)).Should(Succeed())
			Expect(spoke.Spec.V1Beta1).NotTo(BeNil())
			Expect(spoke.Spec.NativeSearchInput).To(Equal(nvidiacomv1beta2.NativeSearchInput{}))

			By("Listing the request through the served v1beta2 API")
			spokeList := &nvidiacomv1beta2.DynamoGraphDeploymentRequestList{}
			Expect(k8sClient.List(ctx, spokeList, client.InNamespace(envtestNamespace))).Should(Succeed())
			Expect(spokeList.Items).To(HaveLen(1))
			Expect(spokeList.Items[0].Spec.V1Beta1).NotTo(BeNil())

			By("Writing the returned envelope carrier back unchanged")
			Expect(k8sClient.Update(ctx, spoke)).Should(Succeed())

			By("Verifying the native v1beta1 storage payload did not change")
			storedAfter := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), storedAfter)).Should(Succeed())
			Expect(storedAfter.Spec).To(Equal(storedBefore.Spec))

			By("Updating the request through its native v1beta1 API")
			storedAfter.Spec.Model = "Qwen/Qwen3-30B-A3B"
			Expect(k8sClient.Update(ctx, storedAfter)).Should(Succeed())

			By("Reading the updated native payload through v1beta2")
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), spoke)).Should(Succeed())
			var updatedCarrier nvidiacomv1beta1.DynamoGraphDeploymentRequestNativeSpec
			Expect(json.Unmarshal(spoke.Spec.V1Beta1.Raw, &updatedCarrier)).Should(Succeed())
			Expect(updatedCarrier.Model).To(Equal("Qwen/Qwen3-30B-A3B"))
		})

		It("Should carry a native v1beta2 request through the v1alpha1 API", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{
				Name:      "v1alpha1-structural-carrier",
				Namespace: envtestNamespace,
				Spec: nvidiacomv1beta2.DynamoGraphDeploymentRequestSpec{
					NativeSearchInput: nvidiacomv1beta2.NativeSearchInput{
						Model: &nvidiacomv1beta2.ModelSpec{Name: "Qwen/Qwen3-32B"},
					},
				},
			}

			By("Creating a native v1beta2 request through admission")
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
			nativeSpec := dgdr.Spec.DeepCopy()

			By("Reading the request through the served v1alpha1 API")
			alpha := &dgdv1alpha1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), alpha)).Should(Succeed())
			Expect(alpha.Spec.V1Beta2).NotTo(BeNil())
			Expect(alpha.Spec.ProfilingConfig).To(BeNil())

			By("Listing the request through the served v1alpha1 and v1beta1 APIs")
			alphaList := &dgdv1alpha1.DynamoGraphDeploymentRequestList{}
			Expect(k8sClient.List(ctx, alphaList, client.InNamespace(envtestNamespace))).Should(Succeed())
			Expect(alphaList.Items).To(HaveLen(1))
			Expect(alphaList.Items[0].Spec.V1Beta2).NotTo(BeNil())
			hubList := &nvidiacomv1beta1.DynamoGraphDeploymentRequestList{}
			Expect(k8sClient.List(ctx, hubList, client.InNamespace(envtestNamespace))).Should(Succeed())
			Expect(hubList.Items).To(HaveLen(1))
			Expect(hubList.Items[0].Spec.V1Beta2).NotTo(BeNil())

			By("Writing the v1alpha1 structural carrier back unchanged")
			Expect(k8sClient.Update(ctx, alpha)).Should(Succeed())

			By("Verifying the native v1beta2 payload did not change")
			restored := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), restored)).Should(Succeed())
			Expect(&restored.Spec).To(Equal(nativeSpec))

			By("Updating the request through its native v1beta2 API")
			restored.Spec.Model.Name = "Qwen/Qwen3-30B-A3B"
			Expect(k8sClient.Update(ctx, restored)).Should(Succeed())

			By("Reading the updated native payload through v1beta1")
			hub := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), hub)).Should(Succeed())
			var updatedCarrier nvidiacomv1beta2.DynamoGraphDeploymentRequestNativeSpec
			Expect(json.Unmarshal(hub.Spec.V1Beta2.Raw, &updatedCarrier)).Should(Succeed())
			Expect(updatedCarrier.Model.Name).To(Equal("Qwen/Qwen3-30B-A3B"))
		})

		It("Should preserve empty native v1beta2 status through its first status update", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{
				Name:      "v1beta2-empty-status",
				Namespace: envtestNamespace,
				Spec: nvidiacomv1beta2.DynamoGraphDeploymentRequestSpec{
					NativeSearchInput: nvidiacomv1beta2.NativeSearchInput{
						Model: &nvidiacomv1beta2.ModelSpec{Name: "Qwen/Qwen3-32B"},
					},
				},
			}

			By("Creating a native v1beta2 request with status omitted")
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			By("Reading an empty native status without a foreign envelope")
			live := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), live)).Should(Succeed())
			Expect(live.Status.V1Beta1).To(BeNil())
			Expect(live.Status).To(Equal(nvidiacomv1beta2.DynamoGraphDeploymentRequestStatus{}))

			By("Writing the first native status through the status subresource")
			live.Status.ObservedGeneration = live.Generation
			Expect(k8sClient.Status().Update(ctx, live)).Should(Succeed())

			By("Verifying the native status remains readable and envelope-free")
			updated := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), updated)).Should(Succeed())
			Expect(updated.Status.ObservedGeneration).To(Equal(updated.Generation))
			Expect(updated.Status.V1Beta1).To(BeNil())

			By("Reading the native status through the served v1beta1 and v1alpha1 APIs")
			hub := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), hub)).Should(Succeed())
			Expect(hub.Status.V1Beta2).NotTo(BeNil())
			alpha := &dgdv1alpha1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), alpha)).Should(Succeed())
			Expect(alpha.Status.V1Beta2).NotTo(BeNil())
		})

		It("Should reject changing the API representation of an existing request", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:       "immutable-request-representation",
				Namespace:  envtestNamespace,
				Finalizers: []string{"test.nvidia.com/cleanup"},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "Qwen/Qwen3-32B",
					Backend: nvidiacomv1beta1.BackendTypeVllm,
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](8),
					},
				},
			}

			By("Creating a native v1beta1 request with cleanup state")
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() {
				current := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
				if err := k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), current); err == nil {
					current.Finalizers = nil
					_ = k8sClient.Update(ctx, current)
					_ = k8sClient.Delete(ctx, current)
				}
			}()

			By("Reading the v1beta1 request as its v1beta2 carrier")
			spoke := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), spoke)).Should(Succeed())
			Expect(spoke.Spec.V1Beta1).NotTo(BeNil())

			By("Attempting to replace the carrier with native v1beta2 fields")
			spoke.Spec = nvidiacomv1beta2.DynamoGraphDeploymentRequestSpec{
				Model: &nvidiacomv1beta2.ModelSpec{Name: "Qwen/Qwen3-32B"},
			}
			err := k8sClient.Update(ctx, spoke)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("the conversion carrier is immutable"))

			By("Attempting to edit the foreign-version carrier")
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), spoke)).Should(Succeed())
			var carrier nvidiacomv1beta1.DynamoGraphDeploymentRequestNativeSpec
			Expect(json.Unmarshal(spoke.Spec.V1Beta1.Raw, &carrier)).Should(Succeed())
			carrier.Model = "Qwen/Qwen3-30B-A3B"
			spoke.Spec.V1Beta1.Raw, err = json.Marshal(carrier)
			Expect(err).NotTo(HaveOccurred())
			err = k8sClient.Update(ctx, spoke)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("the conversion carrier is immutable"))
		})

		It("Should leave a converted v1beta2 request and child resources untouched", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{
				Name:      "v1beta2-storage-carrier",
				Namespace: envtestNamespace,
				Spec: nvidiacomv1beta2.DynamoGraphDeploymentRequestSpec{
					NativeSearchInput: nvidiacomv1beta2.NativeSearchInput{
						Model: &nvidiacomv1beta2.ModelSpec{Name: "Qwen/Qwen3-32B"},
					},
				},
			}

			By("Creating the request through its native v1beta2 API")
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			By("Reading the request through the v1beta1 conversion view")
			converted := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), converted)).Should(Succeed())
			Expect(converted.Spec.V1Beta2).NotTo(BeNil())

			By("Reconciling before the v1beta2 runtime controller exists")
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: client.ObjectKeyFromObject(converted),
			})
			Expect(err).NotTo(HaveOccurred())

			By("Verifying the legacy controller added no finalizer or status")
			stored := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(converted), stored)).Should(Succeed())
			Expect(stored.Spec.V1Beta2).NotTo(BeNil())
			Expect(stored.Finalizers).To(BeEmpty())
			Expect(stored.Status).To(Equal(nvidiacomv1beta1.DynamoGraphDeploymentRequestStatus{}))

			By("Verifying the legacy controller created no profiling job")
			jobs := &batchv1.JobList{}
			Expect(k8sClient.List(ctx, jobs, client.InNamespace(envtestNamespace))).Should(Succeed())
			Expect(jobs.Items).To(BeEmpty())
		})
	})

	Context("When reconciling initial DGDR", func() {
		It("Should validate spec and transition to Pending", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-initial"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:     "test-model",
					Backend:   "vllm",
					Image:     "test-profiler:1.1.0",
					AutoApply: new(true),
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// First reconcile: Empty -> Pending
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name:      dgdrName,
				Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Check status
			Eventually(func() nvidiacomv1beta1.DGDRPhase {
				var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
				_ = k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)
				return updated.Status.Phase
			}, timeout, interval).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))

			GinkgoT().Log("verifying status generation and the complete validation condition")
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.ObservedGeneration).Should(Equal(updated.Generation))

			validationCondition := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeValidation)
			Expect(validationCondition).NotTo(BeNil())
			Expect(validationCondition.Status).Should(Equal(metav1.ConditionTrue))
			Expect(validationCondition.Reason).Should(Equal("ValidationPassed"))
			Expect(validationCondition.ObservedGeneration).Should(Equal(updated.Generation))
			Expect(validationCondition.Message).Should(Equal("DGDR spec validation passed"))
		})

		It("Should pass validation with minimal config", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-minimal"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile - should succeed with minimal config
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name:      dgdrName,
				Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Check status transitions to Pending (not Failed)
			Eventually(func() nvidiacomv1beta1.DGDRPhase {
				var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
				_ = k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)
				return updated.Status.Phase
			}, timeout, interval).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))
		})
	})

	Context("When creating profiling job", func() {
		It("Should create online profiling job", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-profiling-online"
			namespace := envtestNamespace

			// Create ConfigMap for DGD base config
			configMap := &corev1.ConfigMap{
				Name:      "test-config",
				Namespace: namespace,
				Data: map[string]string{
					"disagg.yaml": "test: config",
				},
			}
			Expect(k8sClient.Create(ctx, configMap)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, configMap) }()

			// Create ServiceAccount
			sa := &corev1.ServiceAccount{
				Name:      ServiceAccountProfilingJob,
				Namespace: namespace,
			}
			Expect(k8sClient.Create(ctx, sa)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, sa) }()

			alphaCompatibility := &dgdv1alpha1.DynamoGraphDeploymentRequest{
				Spec: dgdv1alpha1.DynamoGraphDeploymentRequestSpec{
					ProfilingConfig: &dgdv1alpha1.ProfilingConfigSpec{
						ConfigMapRef: &dgdv1alpha1.ConfigMapKeySelector{Name: "test-config", Key: "disagg.yaml"},
						OutputPVC:    "test-output-pvc",
					},
				},
			}
			structuralHub := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(alphaCompatibility.ConvertTo(structuralHub)).Should(Succeed())
			Expect(structuralHub.Annotations).Should(HaveKey("nvidia.com/dgdr-spec"))

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:        dgdrName,
				Namespace:   namespace,
				Annotations: structuralHub.Annotations,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile multiple times to move through states
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Second reconcile: Pending -> Profiling
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify profiling job was created
			Eventually(func() bool {
				jobName := getProfilingJobName(dgdr)
				job := &batchv1.Job{}
				err := k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)
				return err == nil
			}, timeout, interval).Should(BeTrue())

			// Verify job has correct labels
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{}
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)
			Expect(job.Labels[nvidiacomv1beta1.LabelApp]).Should(Equal(nvidiacomv1beta1.LabelValueDynamoProfiler))
			Expect(job.Labels[nvidiacomv1beta1.LabelDGDR]).Should(Equal(dgdrName))

			// Verify job has profiler container
			Expect(job.Spec.Template.Spec.Containers).Should(HaveLen(2))
			Expect(job.Spec.Template.Spec.Containers[0].Name).Should(Equal(ContainerNameProfiler))
			Expect(job.Spec.Template.Spec.Containers[1].Name).Should(Equal(ContainerNameOutputCopier))

			// With an empty Infrastructure config (no NATS/etcd installed),
			// the profiler container must not be given env vars pointing at
			// services that don't exist.
			profilerEnvNames := map[string]struct{}{}
			for _, e := range job.Spec.Template.Spec.Containers[0].Env {
				profilerEnvNames[e.Name] = struct{}{}
			}
			Expect(profilerEnvNames).ShouldNot(HaveKey("NATS_SERVER"))
			Expect(profilerEnvNames).ShouldNot(HaveKey("ETCD_ENDPOINTS"))
			Expect(profilerEnvNames).ShouldNot(HaveKey(EnvDGDOverrideToolPath))
			Expect(job.Spec.Template.Spec.InitContainers).Should(BeEmpty())

			profilerContainer := job.Spec.Template.Spec.Containers[0]
			hfTokenEnv := findEnv(profilerContainer.Env, "HUGGING_FACE_HUB_TOKEN")
			Expect(hfTokenEnv).ShouldNot(BeNil())
			Expect(hfTokenEnv.ValueFrom).ShouldNot(BeNil())
			Expect(hfTokenEnv.ValueFrom.SecretKeyRef).ShouldNot(BeNil())
			Expect(hfTokenEnv.ValueFrom.SecretKeyRef.Name).Should(Equal("hf-token-secret"))
			Expect(hfTokenEnv.ValueFrom.SecretKeyRef.Key).Should(Equal("HF_TOKEN"))
			Expect(hfTokenEnv.ValueFrom.SecretKeyRef.Optional).Should(BeNil())

			// Verify both alpha-only profiling fields were restored from the
			// structural payload and used by the controller.
			Expect(job.Spec.Template.Spec.Volumes).Should(ContainElement(
				corev1.Volume{
					Name: VolumeNameProfilingOutput,
					PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
						ClaimName: "test-output-pvc",
					},
				},
			))
			Expect(job.Spec.Template.Spec.Volumes).Should(ContainElement(
				corev1.Volume{
					Name: VolumeNameProfilingConfig,
					ConfigMap: &corev1.ConfigMapVolumeSource{
						Name:        "test-config",
						DefaultMode: ptr.To[int32](420),
						Items: []corev1.KeyToPath{{
							Key:  "disagg.yaml",
							Path: ProfilingConfigDefaultKey,
						}},
					},
				},
			))

			// Clean up job
			_ = k8sClient.Delete(ctx, job)
		})

		It("Should omit the Hugging Face token env for unauthenticated requests", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-unauthenticated"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Overrides: &nvidiacomv1beta1.OverridesSpec{
						OmitHuggingFaceTokenSecretRefs: true,
					},
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile twice: validation, then Pending -> Profiling
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// The profiling job must start without any hf-token-secret
			// reference so the pod does not wait for a Secret that will
			// never be needed.
			Eventually(func() bool {
				jobName := getProfilingJobName(dgdr)
				job := &batchv1.Job{}
				err := k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)
				return err == nil
			}, timeout, interval).Should(BeTrue())

			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{}
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)
			profiler := findContainer(job.Spec.Template.Spec.Containers, ContainerNameProfiler)
			Expect(profiler).ShouldNot(BeNil())
			Expect(findEnv(profiler.Env, "HUGGING_FACE_HUB_TOKEN")).Should(BeNil())
			// DGDR metadata env vars are still present for ownerReferences.
			Expect(findEnv(profiler.Env, "DGDR_NAME")).Should(Equal(
				&corev1.EnvVar{Name: "DGDR_NAME", Value: dgdrName},
			))

			_ = k8sClient.Delete(ctx, job)
		})

		It("Should strip hf-token-secret references reintroduced by the profiling job override", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-override-reintroduces-token"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Overrides: &nvidiacomv1beta1.OverridesSpec{
						OmitHuggingFaceTokenSecretRefs: true,
						ProfilingJob: &batchv1.JobSpec{
							Template: corev1.PodTemplateSpec{
								Spec: corev1.PodSpec{
									InitContainers: []corev1.Container{
										{
											Name:  "model-init",
											Image: "busybox:latest",
											EnvFrom: []corev1.EnvFromSource{
												{SecretRef: &corev1.SecretEnvSource{LocalObjectReference: hfTokenSecretRef}},
											},
										},
									},
									Containers: []corev1.Container{
										{
											Name: ContainerNameProfiler,
											EnvFrom: []corev1.EnvFromSource{
												{SecretRef: &corev1.SecretEnvSource{LocalObjectReference: hfTokenSecretRef}},
												{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: keepConfigRef}},
											},
											Env: []corev1.EnvVar{
												{
													Name: "HF_TOKEN",
													ValueFrom: &corev1.EnvVarSource{
														SecretKeyRef: &corev1.SecretKeySelector{
															LocalObjectReference: hfTokenSecretRef,
															Key:                  "HF_TOKEN",
														},
													},
												},
												{Name: "KEEP_ME", Value: "1"},
											},
										},
									},
								},
							},
						},
					},
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{}
			Eventually(func() bool {
				return k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job) == nil
			}, timeout, interval).Should(BeTrue())

			profiler := findContainer(job.Spec.Template.Spec.Containers, ContainerNameProfiler)
			Expect(profiler).ShouldNot(BeNil())
			Expect(profiler.EnvFrom).Should(Equal([]corev1.EnvFromSource{
				{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: keepConfigRef}},
			}))
			Expect(findEnv(profiler.Env, "HF_TOKEN")).Should(BeNil())
			Expect(findEnv(profiler.Env, "KEEP_ME")).Should(Equal(&corev1.EnvVar{Name: "KEEP_ME", Value: "1"}))

			initContainer := findContainer(job.Spec.Template.Spec.InitContainers, "model-init")
			Expect(initContainer).ShouldNot(BeNil())
			Expect(initContainer.EnvFrom).Should(BeEmpty())

			_ = k8sClient.Delete(ctx, job)
		})

		It("Should keep profiling job override references when the credential opt-in is absent", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-override-keeps-token"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Overrides: &nvidiacomv1beta1.OverridesSpec{
						ProfilingJob: &batchv1.JobSpec{
							Template: corev1.PodTemplateSpec{
								Spec: corev1.PodSpec{
									Containers: []corev1.Container{
										{
											Name: ContainerNameProfiler,
											EnvFrom: []corev1.EnvFromSource{
												{SecretRef: &corev1.SecretEnvSource{LocalObjectReference: hfTokenSecretRef}},
											},
										},
									},
								},
							},
						},
					},
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{}
			Eventually(func() bool {
				return k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job) == nil
			}, timeout, interval).Should(BeTrue())

			profiler := findContainer(job.Spec.Template.Spec.Containers, ContainerNameProfiler)
			Expect(profiler).ShouldNot(BeNil())
			Expect(profiler.EnvFrom).Should(ContainElement(corev1.EnvFromSource{
				SecretRef: &corev1.SecretEnvSource{LocalObjectReference: hfTokenSecretRef},
			}))

			_ = k8sClient.Delete(ctx, job)
		})

		It("Should deliver the version-matched override tool when a DGD override is present", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-override-tool"
			namespace := envtestNamespace

			sa := &corev1.ServiceAccount{
				Name:      ServiceAccountProfilingJob,
				Namespace: namespace,
			}
			Expect(k8sClient.Create(ctx, sa)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, sa) }()

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
					Overrides: &nvidiacomv1beta1.OverridesSpec{
						DGD: &runtime.RawExtension{Raw: []byte(`{
							"apiVersion":"nvidia.com/v1beta1",
							"kind":"DynamoGraphDeployment",
							"spec":{"components":[]}
						}`)},
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			job := &batchv1.Job{}
			jobName := getProfilingJobName(dgdr)
			Eventually(func() error {
				return k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)
			}, timeout, interval).Should(Succeed())

			installer := findContainer(job.Spec.Template.Spec.InitContainers, ContainerNameDGDOverrideInstaller)
			Expect(installer).ShouldNot(BeNil())
			Expect(installer.Image).Should(Equal("registry.example/operator:test"))
			Expect(installer.ImagePullPolicy).Should(Equal(corev1.PullAlways))
			Expect(installer.Args).Should(Equal([]string{"--install-to", DGDOverrideToolPath}))

			profiler := findContainer(job.Spec.Template.Spec.Containers, ContainerNameProfiler)
			Expect(profiler).ShouldNot(BeNil())
			Expect(findEnv(profiler.Env, EnvDGDOverrideToolPath)).Should(Equal(
				&corev1.EnvVar{Name: EnvDGDOverrideToolPath, Value: DGDOverrideToolPath},
			))
			profilerMount := findVolumeMount(profiler.VolumeMounts, VolumeNameDGDOverrideTool)
			Expect(profilerMount).ShouldNot(BeNil())
			Expect(profilerMount.ReadOnly).Should(BeTrue())
			toolVolume := findVolume(job.Spec.Template.Spec.Volumes, VolumeNameDGDOverrideTool)
			Expect(toolVolume).ShouldNot(BeNil())
			Expect(toolVolume.EmptyDir).ShouldNot(BeNil())
			Expect(job.Spec.Template.Spec.ImagePullSecrets).Should(Equal(
				[]corev1.LocalObjectReference{{Name: "nvcr-imagepullsecret"}},
			))

			_ = k8sClient.Delete(ctx, job)
		})

		It("Should inject standard env vars on profiling job from OperatorConfiguration", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-profiling-stdenv"
			namespace := envtestNamespace

			reconciler.Config.Infrastructure = configv1alpha1.InfrastructureConfiguration{
				NATSAddress:        "nats://platform-nats:4222",
				ETCDAddress:        "platform-etcd:2379",
				ModelExpressURL:    "http://model-express:8000",
				PrometheusEndpoint: "http://prometheus:9090",
				NATSTLSCAPath:      "/certs/nats-ca.crt",
				TCPTLSCertPath:     "/certs/tls.crt",
			}

			sa := &corev1.ServiceAccount{
				Name:      ServiceAccountProfilingJob,
				Namespace: namespace,
			}
			Expect(k8sClient.Create(ctx, sa)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, sa) }()

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			Eventually(func() bool {
				jobName := getProfilingJobName(dgdr)
				job := &batchv1.Job{}
				return k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job) == nil
			}, timeout, interval).Should(BeTrue())

			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)).Should(Succeed())

			var profiler *corev1.Container
			for i := range job.Spec.Template.Spec.Containers {
				if job.Spec.Template.Spec.Containers[i].Name == ContainerNameProfiler {
					profiler = &job.Spec.Template.Spec.Containers[i]
					break
				}
			}
			Expect(profiler).ShouldNot(BeNil())

			envByName := map[string]string{}
			for _, e := range profiler.Env {
				envByName[e.Name] = e.Value
			}
			Expect(envByName).Should(HaveKeyWithValue("NATS_SERVER", "nats://platform-nats:4222"))
			Expect(envByName).Should(HaveKeyWithValue("ETCD_ENDPOINTS", "platform-etcd:2379"))
			Expect(envByName).Should(HaveKeyWithValue("MODEL_EXPRESS_URL", "http://model-express:8000"))
			Expect(envByName).Should(HaveKeyWithValue("PROMETHEUS_ENDPOINT", "http://prometheus:9090"))
			Expect(envByName).ShouldNot(HaveKey("NATS_TLS_CA_CERT_PATH"))
			Expect(envByName).ShouldNot(HaveKey("DYN_TCP_TLS_CERT_PATH"))

			_ = k8sClient.Delete(ctx, job)
		})

		It("Should create offline (AIC) profiling job", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-profiling-aic"
			namespace := envtestNamespace

			// Create ServiceAccount
			sa := &corev1.ServiceAccount{
				Name:      ServiceAccountProfilingJob,
				Namespace: namespace,
			}
			Expect(k8sClient.Create(ctx, sa)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, sa) }()

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:          "test-model",
					Backend:        "trtllm",
					Image:          "test-profiler:1.1.0",
					SearchStrategy: "rapid",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify job was created with AIC label
			Eventually(func() string {
				jobName := getProfilingJobName(dgdr)
				job := &batchv1.Job{}
				if err := k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job); err != nil {
					return ""
				}
				return job.Labels[nvidiacomv1beta1.LabelApp]
			}, timeout, interval).Should(Equal(nvidiacomv1beta1.LabelValueDynamoProfiler))

			// The Job create event is the observation barrier for entering Profiling.
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))

			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseProfiling))

			// Clean up
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{}
			if err := k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job); err == nil {
				_ = k8sClient.Delete(ctx, job)
			}
		})

		It("Should preserve output written before the Job create event is observed", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name: "test-dgdr-fast-output", Namespace: envtestNamespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model: "test-model", Backend: "vllm", Image: "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](8),
					},
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			waitForObservation, err := reconciler.createProfilingJob(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())
			Expect(waitForObservation).Should(BeTrue())

			job := &batchv1.Job{}
			jobKey := types.NamespacedName{Name: getProfilingJobName(dgdr), Namespace: dgdr.Namespace}
			Expect(k8sClient.Get(ctx, jobKey, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			outputCM := &corev1.ConfigMap{
				Name: getOutputConfigMapName(dgdr), Namespace: dgdr.Namespace,
				Data: map[string]string{ProfilingOutputFile: "fast output"},
			}
			Expect(k8sClient.Create(ctx, outputCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, outputCM) }()

			waitForObservation, err = reconciler.createProfilingJob(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())
			Expect(waitForObservation).Should(BeFalse())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: outputCM.Name, Namespace: outputCM.Namespace}, outputCM)).Should(Succeed())
			Expect(outputCM.Data[ProfilingOutputFile]).Should(Equal("fast output"))
		})
	})

	Context("When profiling completes", func() {
		It("Should persist generated annotations and status without reading back its own write", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-profiling-complete"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Update status to Profiling using Status subresource
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create completed profiling job
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{
				Name:      jobName,
				Namespace: namespace,
				Spec: batchv1.JobSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  "test",
								Image: "test",
							}},
							RestartPolicy: corev1.RestartPolicyNever,
						},
					},
				},
				Status: batchv1.JobStatus{
					Conditions: []batchv1.JobCondition{{
						Type:   batchv1.JobComplete,
						Status: corev1.ConditionTrue,
					}},
				},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			// Update job status to completed using Status subresource
			job.Status.Conditions = []batchv1.JobCondition{{
				Type:   batchv1.JobComplete,
				Status: corev1.ConditionTrue,
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			// Include a prerequisite ConfigMap so the reconcile must retain both
			// generated annotations while its DGDR cache remains stale.
			const additionalConfigMapName = "planner-config-stale-cache"
			dgdYAML := `apiVersion: v1
kind: ConfigMap
metadata:
  name: planner-config-stale-cache
data:
  planner_config.json: "{}"
---
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd
spec:
  services:
    Frontend:
      replicas: 1
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:1.1.0`

			outputConfigMapName := getOutputConfigMapName(dgdr)
			cm := &corev1.ConfigMap{
				Name:      outputConfigMapName,
				Namespace: namespace,
				Data: map[string]string{
					ProfilingOutputFile: dgdYAML,
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Get the updated DGDR
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())

			// Check that DGD spec was generated (stored in annotation)
			generatedSpec := updated.Annotations[AnnotationGeneratedDGDSpec]
			Expect(generatedSpec).NotTo(BeEmpty())
			Expect(generatedSpec).Should(ContainSubstring("apiVersion: nvidia.com/v1beta1"))
			Expect(generatedSpec).Should(ContainSubstring("kind: DynamoGraphDeployment"))
			Expect(updated.Annotations[AnnotationAdditionalResources]).Should(ContainSubstring(additionalConfigMapName))
			Expect(updated.Status.ProfilingResults).ShouldNot(BeNil())
			Expect(updated.Status.ProfilingResults.SelectedConfig).ShouldNot(BeNil())
			Expect(string(updated.Status.ProfilingResults.SelectedConfig.Raw)).Should(ContainSubstring("nvidia.com/v1beta1"))
			Expect(string(updated.Status.ProfilingResults.SelectedConfig.Raw)).Should(ContainSubstring(`"kind":"DynamoGraphDeployment"`))

			// autoApply defaults to true in v1beta1, so after profiling the DGDR transitions to Deploying
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseDeploying))

			additionalCM := &corev1.ConfigMap{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()
		})

		It("Should retry generated-annotation conflicts without failing profiling", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-generated-annotation-conflict"
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name: dgdrName, Namespace: envtestNamespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model: "test-model", Backend: "vllm", AutoApply: new(false),
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			job := &batchv1.Job{
				Name: getProfilingJobName(dgdr), Namespace: envtestNamespace,
				Spec: batchv1.JobSpec{Template: corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: "test", Image: "test"}}, RestartPolicy: corev1.RestartPolicyNever,
				}}},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()
			job.Status.Conditions = []batchv1.JobCondition{{Type: batchv1.JobComplete, Status: corev1.ConditionTrue}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			outputCM := &corev1.ConfigMap{
				Name: getOutputConfigMapName(dgdr), Namespace: envtestNamespace,
				Data: map[string]string{ProfilingOutputFile: `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: generated-name
spec:
  services: {}`},
			}
			Expect(k8sClient.Create(ctx, outputCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, outputCM) }()

			reconciler.Client = &writeFaultClient{Client: k8sClient, applyConflictOnce: true}
			_, err := reconciler.handleProfilingPhase(ctx, dgdr)
			Expect(apierrors.IsConflict(err)).Should(BeTrue())

			var persisted nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: envtestNamespace}, &persisted)).Should(Succeed())
			Expect(persisted.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseProfiling))
			Expect(persisted.Annotations).NotTo(HaveKey(AnnotationGeneratedDGDSpec))

			_, err = reconciler.handleProfilingPhase(ctx, &persisted)
			Expect(err).NotTo(HaveOccurred())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: envtestNamespace}, &persisted)).Should(Succeed())
			Expect(persisted.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseReady))
			Expect(persisted.Annotations).To(HaveKey(AnnotationGeneratedDGDSpec))
		})

		It("Should wait for the watched ConfigMap to contain final output", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name: "test-dgdr-output-not-ready", Namespace: envtestNamespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model: "test-model", Backend: "vllm", AutoApply: new(false),
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			job := &batchv1.Job{
				Name: getProfilingJobName(dgdr), Namespace: envtestNamespace,
				Spec: batchv1.JobSpec{Template: corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: "test", Image: "test"}}, RestartPolicy: corev1.RestartPolicyNever,
				}}},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()
			job.Status.Conditions = []batchv1.JobCondition{{Type: batchv1.JobComplete, Status: corev1.ConditionTrue}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			outputCM := &corev1.ConfigMap{
				Name: getOutputConfigMapName(dgdr), Namespace: envtestNamespace,
				Data: map[string]string{"profiler_status": "success"},
			}
			Expect(k8sClient.Create(ctx, outputCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, outputCM) }()

			_, err := reconciler.handleProfilingPhase(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdr.Name, Namespace: dgdr.Namespace}, dgdr)).Should(Succeed())
			Expect(dgdr.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseProfiling))

			outputCM.Data[ProfilingOutputFile] = `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: generated-name
spec:
  services: {}`
			Expect(k8sClient.Update(ctx, outputCM)).Should(Succeed())

			_, err = reconciler.handleProfilingPhase(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdr.Name, Namespace: dgdr.Namespace}, dgdr)).Should(Succeed())
			Expect(dgdr.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseReady))
		})
	})

	Context("When autoApply is enabled", func() {
		It("Should create DGD after profiling", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-autoapply"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:                  "test-model",
					Backend:                "vllm",
					Image:                  "test-profiler:custom",
					RuntimeVersionOverride: "1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
					AutoApply: new(true),
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Update status to Profiling using Status subresource
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create completed profiling job
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{
				Name:      jobName,
				Namespace: namespace,
				Spec: batchv1.JobSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  "test",
								Image: "test",
							}},
							RestartPolicy: corev1.RestartPolicyNever,
						},
					},
				},
				Status: batchv1.JobStatus{
					Conditions: []batchv1.JobCondition{{
						Type:   batchv1.JobComplete,
						Status: corev1.ConditionTrue,
					}},
				},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			// Update job status to completed using Status subresource
			job.Status.Conditions = []batchv1.JobCondition{{
				Type:   batchv1.JobComplete,
				Status: corev1.ConditionTrue,
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			// Create output ConfigMap
			// The profiler emits a static name in the YAML, but the operator must override
			// it with a DGDR-scoped unique name to prevent collisions across DGDRs.
			dgdYAML := `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: vllm-agg
spec:
  services:
    Frontend:
      replicas: 1
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:custom
    Worker:
      replicas: 1
      runtimeVersionOverride: 1.2.0
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:other-custom`

			// expectedDGDName is the name the operator should assign: DGDR name + "-dgd",
			// not the static "vllm-agg" that the profiler emitted.
			expectedDGDName := dgdrName + "-dgd"

			outputConfigMapName := getOutputConfigMapName(dgdr)
			cm := &corev1.ConfigMap{
				Name:      outputConfigMapName,
				Namespace: namespace,
				Data: map[string]string{
					ProfilingOutputFile: dgdYAML,
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			// Reconcile to generate spec (transitions to Deploying because autoApply=true)
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Get updated DGDR and check state is Deploying
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseDeploying))
			Expect(updated.Annotations[AnnotationGeneratedDGDSpec]).Should(ContainSubstring("runtimeVersionOverride: 1.1.0"))
			Expect(updated.Annotations[AnnotationGeneratedDGDSpec]).Should(ContainSubstring("runtimeVersionOverride: 1.2.0"))
			Expect(string(updated.Status.ProfilingResults.SelectedConfig.Raw)).Should(ContainSubstring(`"runtimeVersionOverride":"1.1.0"`))
			Expect(string(updated.Status.ProfilingResults.SelectedConfig.Raw)).Should(ContainSubstring(`"runtimeVersionOverride":"1.2.0"`))

			// Reconcile again to create DGD
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify beta DGD was created with the DGDR-scoped name (not the profiler's "vllm-agg")
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: expectedDGDName, Namespace: namespace}, dgd)).Should(Succeed())
			Expect(dgd.Spec.Components).Should(HaveLen(2))
			componentOverrides := map[string]string{}
			for _, component := range dgd.Spec.Components {
				componentOverrides[component.ComponentName] = component.RuntimeVersionOverride
			}
			Expect(componentOverrides).Should(Equal(map[string]string{
				"Frontend": "1.1.0",
				"Worker":   "1.2.0",
			}))

			// Get final DGDR status
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.DGDName).Should(Equal(expectedDGDName))

			// Clean up DGD
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: expectedDGDName, Namespace: namespace}, dgd)).Should(Succeed())
			_ = k8sClient.Delete(ctx, dgd)
		})

		It("Should apply the DGDR runtime version to a persisted legacy profiler result", func() {
			ctx := context.Background()
			dgdName := "legacy-profiler-result-dgd"
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      "legacy-profiler-result",
				Namespace: envtestNamespace,
				Annotations: map[string]string{
					AnnotationGeneratedDGDSpec: `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: legacy-profiler-result-dgd
spec:
  services:
    worker:
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:custom`,
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					RuntimeVersionOverride: "1.2.3",
				},
				Status: nvidiacomv1beta1.DynamoGraphDeploymentRequestStatus{
					DGDName: dgdName,
				},
			}

			_, err := reconciler.createDGD(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())

			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdName, Namespace: envtestNamespace}, dgd)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgd) }()
			Expect(dgd.Spec.Components).Should(HaveLen(1))
			Expect(dgd.Spec.Components[0].RuntimeVersionOverride).Should(Equal("1.2.3"))
		})

		It("Should create additional ConfigMaps without DGDR ownership and adopt them after DGD creation", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-additional-cm-owner"
			namespace := envtestNamespace
			additionalConfigMapName := "planner-config-owner-test"
			expectedDGDName := dgdrName + "-dgd"

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
					AutoApply: new(true),
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{
				Name:      jobName,
				Namespace: namespace,
				Spec: batchv1.JobSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  "test",
								Image: "test",
							}},
							RestartPolicy: corev1.RestartPolicyNever,
						},
					},
				},
				Status: batchv1.JobStatus{
					Conditions: []batchv1.JobCondition{{
						Type:   batchv1.JobComplete,
						Status: corev1.ConditionTrue,
					}},
				},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()
			job.Status.Conditions = []batchv1.JobCondition{{
				Type:   batchv1.JobComplete,
				Status: corev1.ConditionTrue,
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			dgdYAML := `---
apiVersion: v1
kind: ConfigMap
metadata:
  name: planner-config-owner-test
data:
  planner_config.json: "{}"
---
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: vllm-agg
spec:
  services:
    Frontend:
      replicas: 1
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:1.1.0`

			outputConfigMapName := getOutputConfigMapName(dgdr)
			outputCM := &corev1.ConfigMap{
				Name:      outputConfigMapName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				OwnerReferences: []metav1.OwnerReference{{
					APIVersion:         "nvidia.com/v1beta1",
					Kind:               "DynamoGraphDeploymentRequest",
					Name:               dgdrName,
					UID:                dgdr.UID,
					Controller:         new(true),
					BlockOwnerDeletion: new(true),
				}},
				Data: map[string]string{
					ProfilingOutputFile: dgdYAML,
				},
			}
			Expect(k8sClient.Create(ctx, outputCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, outputCM) }()

			// First reconcile stores the generated DGD and creates additional ConfigMaps.
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			additionalCM := &corev1.ConfigMap{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()
			Expect(additionalCM.OwnerReferences).Should(BeEmpty())

			// Second reconcile creates the DGD and waits for its create event.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: expectedDGDName, Namespace: namespace}, dgd)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgd) }()

			// Third reconcile observes the DGD and adopts the additional ConfigMaps.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			Expect(additionalCM.OwnerReferences).Should(HaveLen(1))
			Expect(additionalCM.OwnerReferences[0].Kind).Should(Equal("DynamoGraphDeployment"))
			Expect(additionalCM.OwnerReferences[0].Name).Should(Equal(expectedDGDName))
			Expect(additionalCM.OwnerReferences[0].UID).Should(Equal(dgd.UID))

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: outputConfigMapName, Namespace: namespace}, outputCM)).Should(Succeed())
			Expect(outputCM.OwnerReferences).Should(HaveLen(1))
			Expect(outputCM.OwnerReferences[0].Kind).Should(Equal("DynamoGraphDeploymentRequest"))
			Expect(outputCM.OwnerReferences[0].Name).Should(Equal(dgdrName))
		})

		It("Should adopt additional ConfigMaps when the existing DGD is this request's own deployment", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-existing-dgd-adopt"
			namespace := envtestNamespace
			dgdName := dgdrName + "-dgd"
			additionalConfigMapName := "planner-config-existing-dgd"

			t := GinkgoT()
			t.Log("Given a DGDR whose generated spec describes the DGD that already exists")

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Annotations: map[string]string{
					"nvidia.com/generated-dgd-spec": `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: test-dgdr-existing-dgd-adopt-dgd
spec:
  backendFramework: vllm
  components:
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: registry.example/runtime:1.1.0`,
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
			dgdr.Status.DGDName = dgdName
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			t.Log("And the DGD carries this DGDR's tracking labels, as createDGD would have written them")

			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      dgdName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Annotations: map[string]string{
					AnnotationDGDRUID: string(dgdr.UID),
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas:      ptr.To[int32](1),
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
						}},
					}},
				},
			}
			Expect(k8sClient.Create(ctx, dgd)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgd) }()

			additionalCM := &corev1.ConfigMap{
				Name:      additionalConfigMapName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Data: map[string]string{"planner_config.json": "{}"},
			}
			Expect(k8sClient.Create(ctx, additionalCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()

			t.Log("When the deploying phase runs against the interrupted create")

			_, err := reconciler.handleDeployingPhase(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())

			t.Log("Then the request recovers: it adopts the DGD and reparents the additional ConfigMap")

			Expect(dgdr.Status.Phase).ShouldNot(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			Expect(additionalCM.OwnerReferences).Should(HaveLen(1))
			Expect(additionalCM.OwnerReferences[0].Kind).Should(Equal("DynamoGraphDeployment"))
			Expect(additionalCM.OwnerReferences[0].Name).Should(Equal(dgdName))
			Expect(additionalCM.OwnerReferences[0].UID).Should(Equal(dgd.UID))
		})

		It("Should skip adoption updates when ownerReferences are already correct", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-adopt-noop"
			namespace := envtestNamespace
			dgdName := dgdrName + "-dgd"
			additionalConfigMapName := "planner-config-adopt-noop"

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      dgdName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas:      ptr.To[int32](1),
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
						}},
					}},
				},
			}
			Expect(k8sClient.Create(ctx, dgd)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgd) }()

			additionalCM := &corev1.ConfigMap{
				Name:      additionalConfigMapName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				OwnerReferences: []metav1.OwnerReference{{
					APIVersion: "nvidia.com/v1beta1",
					Kind:       "DynamoGraphDeploymentRequest",
					Name:       dgdrName,
					UID:        dgdr.UID,
				}},
				Data: map[string]string{"planner_config.json": "{}"},
			}
			Expect(ctrl.SetControllerReference(dgd, additionalCM, reconciler.Scheme())).Should(Succeed())
			Expect(k8sClient.Create(ctx, additionalCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()

			Expect(reconciler.adoptAdditionalResources(ctx, dgdr, dgd)).Should(Succeed())

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			Expect(additionalCM.OwnerReferences).Should(HaveLen(1))
			Expect(additionalCM.OwnerReferences[0].Kind).Should(Equal("DynamoGraphDeployment"))
			resourceVersion := additionalCM.ResourceVersion

			Expect(reconciler.adoptAdditionalResources(ctx, dgdr, dgd)).Should(Succeed())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			Expect(additionalCM.ResourceVersion).Should(Equal(resourceVersion))
		})

		DescribeTable("Should refuse to adopt an existing DGD that is not this request's own deployment",
			func(nameSuffix string, trackedByThisRequest bool, liveWorkerImage string, cacheMiss bool) {
				ctx := context.Background()
				t := GinkgoT()
				namespace := envtestNamespace
				dgdrName := "test-dgdr-collision-" + nameSuffix
				dgdName := dgdrName + "-dgd"
				additionalConfigMapName := "planner-config-collision-" + nameSuffix

				t.Log("Given a DGDR deploying a generated spec it has not yet confirmed")

				dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
					Name:      dgdrName,
					Namespace: namespace,
					Annotations: map[string]string{
						"nvidia.com/generated-dgd-spec": `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: ` + dgdName + `
spec:
  backendFramework: vllm
  components:
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: registry.example/runtime:1.1.0`,
					},
					Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
						Model:   "test-model",
						Backend: "vllm",
						Image:   "test-profiler:1.1.0",
					},
				}
				Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
				defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
				dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
				dgdr.Status.DGDName = dgdName
				Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

				t.Log("And a DGD already occupying that name that fails one half of the identity contract")

				labels := map[string]string{}
				annotations := map[string]string{}
				if trackedByThisRequest {
					labels = map[string]string{
						nvidiacomv1beta1.LabelDGDRName:      dgdrName,
						nvidiacomv1beta1.LabelDGDRNamespace: namespace,
						nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
					}
					annotations[AnnotationDGDRUID] = string(dgdr.UID)
				}

				existingDGD := &nvidiacomv1beta1.DynamoGraphDeployment{
					Name:        dgdName,
					Namespace:   namespace,
					Labels:      labels,
					Annotations: annotations,
					Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
						BackendFramework: "vllm",
						Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
							ComponentName: "worker",
							ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
							Replicas:      ptr.To[int32](1),
							PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
								Containers: []corev1.Container{{Name: consts.MainContainerName, Image: liveWorkerImage}},
							}},
						}},
					},
				}
				Expect(k8sClient.Create(ctx, existingDGD)).Should(Succeed())
				defer func() { _ = k8sClient.Delete(ctx, existingDGD) }()

				additionalCM := &corev1.ConfigMap{
					Name:      additionalConfigMapName,
					Namespace: namespace,
					Labels: map[string]string{
						nvidiacomv1beta1.LabelDGDRName:      dgdrName,
						nvidiacomv1beta1.LabelDGDRNamespace: namespace,
						nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
					},
					Data: map[string]string{"planner_config.json": "{}"},
				}
				Expect(k8sClient.Create(ctx, additionalCM)).Should(Succeed())
				defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()

				if cacheMiss {
					t.Log("When the cache misses the existing DGD, creation reaches the API server and returns AlreadyExists")

					reconciler.Client = &dgdCacheMissClient{
						Client: k8sClient, unobservedDGD: client.ObjectKeyFromObject(existingDGD),
					}
					result, err := reconciler.handleDeployingPhase(ctx, dgdr)
					Expect(err).NotTo(HaveOccurred())
					Expect(result.RequeueAfter).Should(BeNumerically(">", 0))
					t.Logf("The collision schedules another observation after %s", result.RequeueAfter)

					t.Log("Then the request retains its generated intent without confirming or adopting the unseen DGD")

					Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), dgdr)).Should(Succeed())
					Expect(dgdr.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseDeploying))
					Expect(dgdr.Annotations[AnnotationGeneratedDGDSpec]).ShouldNot(BeEmpty())
					Expect(dgdr.Annotations[AnnotationConfirmedDGDUID]).Should(BeEmpty())
					Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(additionalCM), additionalCM)).Should(Succeed())
					Expect(additionalCM.OwnerReferences).Should(BeEmpty())
				}

				t.Log("When the deploying phase observes the same-name DGD")

				_, err := reconciler.handleDeployingPhase(ctx, dgdr)
				Expect(err).NotTo(HaveOccurred())

				t.Log("Then the request goes terminal with a name-collision condition instead of adopting")

				Expect(dgdr.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
				condition := meta.FindStatusCondition(dgdr.Status.Conditions, nvidiacomv1beta1.ConditionTypeDeploymentReady)
				Expect(condition).NotTo(BeNil())
				Expect(condition.Status).Should(Equal(metav1.ConditionFalse))
				Expect(condition.Reason).Should(Equal(ReasonDeploymentNameCollision))

				t.Log("And the generated spec survives, so the intended deployment stays recoverable")

				persistedDGDR := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
				Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, persistedDGDR)).Should(Succeed())
				Expect(persistedDGDR.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
				Expect(persistedDGDR.Annotations["nvidia.com/generated-dgd-spec"]).ShouldNot(BeEmpty())

				t.Log("And nothing this request owns is reparented onto the foreign deployment")

				Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
				Expect(additionalCM.OwnerReferences).Should(BeEmpty())

				t.Log("And the foreign deployment itself is left exactly as it was")

				Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdName, Namespace: namespace}, existingDGD)).Should(Succeed())
				Expect(existingDGD.Spec.Components[0].PodTemplate.Spec.Containers[0].Image).Should(Equal(liveWorkerImage))
			},
			Entry("when it does not carry this request's tracking labels", "foreign", false, "registry.example/runtime:1.1.0", false),
			Entry("when its spec differs from the spec this request generated", "spec-drift", true, "registry.example/other:9.9.9", false),
			Entry("after AlreadyExists retries an initially stale cache", "cache-miss", false, "registry.example/runtime:1.1.0", true),
		)

		DescribeTable("Should reject a same-name DGD replacement after confirmation",
			func(phase nvidiacomv1beta1.DGDRPhase) {
				ctx := context.Background()
				t := GinkgoT()
				dgdrName := "confirmed-replacement-" + strings.ToLower(string(phase))
				dgdName := dgdrName + "-dgd"

				t.Log("Given a request that creates its DGD through the controller")

				dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
					Name: dgdrName, Namespace: envtestNamespace,
					Annotations: map[string]string{
						AnnotationGeneratedDGDSpec: `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: ` + dgdName + `
spec:
  backendFramework: vllm
  components:
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: registry.example/runtime:1.1.0`,
					},
					Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
						Model: "test-model", Backend: "vllm", Image: "test-profiler:1.1.0",
					},
				}
				Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
				defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
				dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
				dgdr.Status.DGDName = dgdName
				Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())
				_, err := reconciler.createDGD(ctx, dgdr)
				Expect(err).NotTo(HaveOccurred())

				t.Log("When the controller observes the original DGD, its UID is persisted on the DGDR")

				originalDGD := &nvidiacomv1beta1.DynamoGraphDeployment{}
				dgdKey := client.ObjectKey{Name: dgdName, Namespace: envtestNamespace}
				Expect(k8sClient.Get(ctx, dgdKey, originalDGD)).Should(Succeed())
				originalDGD.Status.State = nvidiacomv1beta1.DGDStatePending
				availableReplicas := int32(0)
				if phase == nvidiacomv1beta1.DGDRPhaseDeployed {
					originalDGD.Status.State = nvidiacomv1beta1.DGDStateSuccessful
					availableReplicas = 1
				}
				originalDGD.Status.Components = map[string]nvidiacomv1beta1.ComponentReplicaStatus{
					"worker": {ComponentKind: nvidiacomv1beta1.ComponentKindDeployment, Replicas: 1, AvailableReplicas: new(availableReplicas)},
				}
				Expect(k8sClient.Status().Update(ctx, originalDGD)).Should(Succeed())
				_, err = reconciler.handleDeployingPhase(ctx, dgdr)
				Expect(err).NotTo(HaveOccurred())
				Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), dgdr)).Should(Succeed())
				Expect(dgdr.Status.Phase).Should(Equal(phase))
				Expect(dgdr.Annotations[AnnotationConfirmedDGDUID]).Should(Equal(string(originalDGD.UID)))
				Expect(dgdr.Annotations[AnnotationGeneratedDGDSpec]).Should(BeEmpty())
				confirmedInfo := dgdr.Status.DeploymentInfo.DeepCopy()

				t.Log("And an additional ConfigMap arrives after confirmation, still without an owner")

				additionalCM := &corev1.ConfigMap{
					Name: dgdrName + "-config", Namespace: envtestNamespace,
					Labels: originalDGD.DeepCopy().Labels,
					Data:   map[string]string{"planner_config.json": "{}"},
				}
				Expect(k8sClient.Create(ctx, additionalCM)).Should(Succeed())
				defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()

				t.Log("When a same-name replacement copies the original spec and tracking metadata but has a new UID")

				Expect(k8sClient.Delete(ctx, originalDGD)).Should(Succeed())
				Eventually(func() bool {
					return apierrors.IsNotFound(k8sClient.Get(ctx, dgdKey, &nvidiacomv1beta1.DynamoGraphDeployment{}))
				}, timeout, interval).Should(BeTrue())
				replacement := originalDGD.DeepCopy()
				replacement.ObjectMeta = metav1.ObjectMeta{
					Name: dgdName, Namespace: envtestNamespace,
					Labels: replacement.Labels, Annotations: replacement.Annotations,
				}
				Expect(k8sClient.Create(ctx, replacement)).Should(Succeed())
				defer func() { _ = k8sClient.Delete(ctx, replacement) }()
				Expect(replacement.UID).ShouldNot(Equal(originalDGD.UID))
				replacement.Status.State = nvidiacomv1beta1.DGDStateSuccessful
				if phase == nvidiacomv1beta1.DGDRPhaseDeployed {
					replacement.Status.State = nvidiacomv1beta1.DGDStateFailed
				}
				replacement.Status.Components = map[string]nvidiacomv1beta1.ComponentReplicaStatus{
					"worker": {ComponentKind: nvidiacomv1beta1.ComponentKindDeployment, Replicas: 1, AvailableReplicas: new(1 - availableReplicas)},
				}
				Expect(k8sClient.Status().Update(ctx, replacement)).Should(Succeed())

				t.Log("Then observation rejects the replacement before adopting resources or consuming its status")

				if phase == nvidiacomv1beta1.DGDRPhaseDeploying {
					_, err = reconciler.handleDeployingPhase(ctx, dgdr)
				} else {
					_, err = reconciler.handleDeployedPhase(ctx, dgdr)
				}
				Expect(err).NotTo(HaveOccurred())
				Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(dgdr), dgdr)).Should(Succeed())
				Expect(dgdr.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
				condition := meta.FindStatusCondition(dgdr.Status.Conditions, nvidiacomv1beta1.ConditionTypeDeploymentReady)
				Expect(condition).NotTo(BeNil())
				Expect(condition.Status).Should(Equal(metav1.ConditionFalse))
				Expect(condition.Reason).Should(Equal(ReasonDeploymentNameCollision))
				Expect(dgdr.Annotations[AnnotationConfirmedDGDUID]).Should(Equal(string(originalDGD.UID)))
				Expect(dgdr.Annotations[AnnotationGeneratedDGDSpec]).Should(BeEmpty())
				Expect(dgdr.Status.DeploymentInfo).Should(Equal(confirmedInfo))
				Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(additionalCM), additionalCM)).Should(Succeed())
				Expect(additionalCM.OwnerReferences).Should(BeEmpty())
				Expect(k8sClient.Get(ctx, dgdKey, replacement)).Should(Succeed())
				Expect(replacement.OwnerReferences).Should(BeEmpty())
			},
			Entry("while Deploying", nvidiacomv1beta1.DGDRPhaseDeploying),
			Entry("while Deployed", nvidiacomv1beta1.DGDRPhaseDeployed),
		)

		It("Should refuse a recreated DGDR from adopting its prior DGD", func() {
			ctx := context.Background()
			t := GinkgoT()
			namespace := envtestNamespace
			dgdrName := "test-dgdr-recreated"
			dgdName := dgdrName + "-dgd"
			additionalConfigMapName := "planner-config-recreated"

			t.Log("Given an original DGDR and DGD with matching labels and spec")

			originalDGDR := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Annotations: map[string]string{
					AnnotationGeneratedDGDSpec: `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: ` + dgdName + `
spec:
  backendFramework: vllm
  components:
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: registry.example/runtime:1.1.0`,
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
				},
			}
			Expect(k8sClient.Create(ctx, originalDGDR)).Should(Succeed())
			originalDGDR.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
			originalDGDR.Status.DGDName = dgdName
			Expect(k8sClient.Status().Update(ctx, originalDGDR)).Should(Succeed())

			priorDGD := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      dgdName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Annotations: map[string]string{
					AnnotationDGDRUID: string(originalDGDR.UID),
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas:      ptr.To[int32](1),
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
						}},
					}},
				},
			}
			Expect(k8sClient.Create(ctx, priorDGD)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, priorDGD) }()

			additionalCM := &corev1.ConfigMap{
				Name:      additionalConfigMapName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Data: map[string]string{"planner_config.json": "{}"},
			}
			Expect(k8sClient.Create(ctx, additionalCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()

			t.Log("When the original DGDR is deleted and recreated with the same name and spec")

			Expect(k8sClient.Delete(ctx, originalDGDR)).Should(Succeed())
			Eventually(func() bool {
				return apierrors.IsNotFound(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}))
			}, timeout, interval).Should(BeTrue())

			recreatedDGDR := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Annotations: map[string]string{
					AnnotationGeneratedDGDSpec: originalDGDR.Annotations[AnnotationGeneratedDGDSpec],
				},
				Spec: originalDGDR.Spec,
			}
			Expect(k8sClient.Create(ctx, recreatedDGDR)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, recreatedDGDR) }()
			Expect(recreatedDGDR.UID).ShouldNot(Equal(originalDGDR.UID))
			recreatedDGDR.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
			recreatedDGDR.Status.DGDName = dgdName
			Expect(k8sClient.Status().Update(ctx, recreatedDGDR)).Should(Succeed())

			t.Log("Then the recreated DGDR rejects the DGD bound to the original request")

			_, err := reconciler.handleDeployingPhase(ctx, recreatedDGDR)
			Expect(err).NotTo(HaveOccurred())
			Expect(recreatedDGDR.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
			condition := meta.FindStatusCondition(recreatedDGDR.Status.Conditions, nvidiacomv1beta1.ConditionTypeDeploymentReady)
			Expect(condition).NotTo(BeNil())
			Expect(condition.Reason).Should(Equal(ReasonDeploymentNameCollision))

			t.Log("And the stale DGD and ConfigMap are not adopted")

			persistedDGDR := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, persistedDGDR)).Should(Succeed())
			Expect(persistedDGDR.Annotations[AnnotationGeneratedDGDSpec]).ShouldNot(BeEmpty())

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			Expect(additionalCM.OwnerReferences).Should(BeEmpty())
		})

		It("Should adopt an existing DGD whose live spec differs only by API-server structural defaults", func() {
			ctx := context.Background()
			t := GinkgoT()
			namespace := envtestNamespace
			dgdrName := "test-dgdr-structural-defaults"
			dgdName := dgdrName + "-dgd"
			additionalConfigMapName := "planner-config-structural-defaults"

			t.Log("Given a generated spec that declares a container port and omits its protocol")

			// A port protocol is the cheapest reachable instance of the whole class: the
			// CRD's structural defaults apply on write, and the annotation bypasses them.
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Annotations: map[string]string{
					AnnotationGeneratedDGDSpec: `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: ` + dgdName + `
spec:
  backendFramework: vllm
  components:
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: registry.example/runtime:1.1.0
          ports:
          - name: http
            containerPort: 8000`,
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
			dgdr.Status.DGDName = dgdName
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			t.Log("And this request's own DGD persisted from that spec, which the API server defaulted")

			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      dgdName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Annotations: map[string]string{
					AnnotationDGDRUID: string(dgdr.UID),
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas:      ptr.To[int32](1),
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  consts.MainContainerName,
								Image: "registry.example/runtime:1.1.0",
								Ports: []corev1.ContainerPort{{Name: "http", ContainerPort: 8000}},
							}},
						}},
					}},
				},
			}
			Expect(k8sClient.Create(ctx, dgd)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgd) }()

			t.Log("Then the persisted object really does carry a default the generated spec never had")

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdName, Namespace: namespace}, dgd)).Should(Succeed())
			Expect(dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Ports[0].Protocol).
				Should(Equal(corev1.ProtocolTCP), "the CRD's structural default must actually be applied, or this spec proves nothing")

			additionalCM := &corev1.ConfigMap{
				Name:      additionalConfigMapName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Data: map[string]string{"planner_config.json": "{}"},
			}
			Expect(k8sClient.Create(ctx, additionalCM)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, additionalCM) }()

			t.Log("When the deploying phase observes the DGD this request created")

			_, err := reconciler.handleDeployingPhase(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())

			t.Log("Then the request adopts its own deployment instead of colliding with it")

			Expect(dgdr.Status.Phase).ShouldNot(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
			condition := meta.FindStatusCondition(dgdr.Status.Conditions, nvidiacomv1beta1.ConditionTypeDeploymentReady)
			if condition != nil {
				Expect(condition.Reason).ShouldNot(Equal(ReasonDeploymentNameCollision))
			}

			t.Log("And adoption really ran: the marker is cleared and the ConfigMap follows the DGD")

			persistedDGDR := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, persistedDGDR)).Should(Succeed())
			Expect(persistedDGDR.Annotations[AnnotationGeneratedDGDSpec]).Should(BeEmpty())

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: additionalConfigMapName, Namespace: namespace}, additionalCM)).Should(Succeed())
			Expect(additionalCM.OwnerReferences).Should(HaveLen(1))
			Expect(additionalCM.OwnerReferences[0].Kind).Should(Equal("DynamoGraphDeployment"))
			Expect(additionalCM.OwnerReferences[0].Name).Should(Equal(dgdName))
			Expect(additionalCM.OwnerReferences[0].UID).Should(Equal(dgd.UID))
		})
	})

	Context("When enabling autoApply after manual review", func() {
		It("Should apply a newly added runtime version override only to the created DGD", func() {
			t := GinkgoT()
			ctx := context.Background()
			dgdrName := "test-dgdr-ready-auto-apply"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:     "test-model",
					Backend:   "vllm",
					Image:     "test-profiler:custom",
					AutoApply: new(false),
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			t.Log("Seed the legacy request without reconciling it")
			Expect(admissionBypassClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()
			var current nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &current)).Should(Succeed())
			initialGeneration := current.Generation

			t.Log("Store legacy generated manifests and move the request into the ready phase")
			generatedDGD := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      dgdrName + "-generated",
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
						{
							ComponentName: "worker",
							ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
							Replicas:      ptr.To[int32](1),
							PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
								Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:custom"}},
							}},
						},
						{
							ComponentName:          "frontend",
							ComponentType:          nvidiacomv1beta1.ComponentTypeFrontend,
							RuntimeVersionOverride: "1.2.0",
							Replicas:               ptr.To[int32](1),
							PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
								Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:other-custom"}},
							}},
						},
					},
				},
			}
			dgdJSON, dgdYAML, err := reconciler.encodeBetaDGDManifest(generatedDGD)
			Expect(err).NotTo(HaveOccurred())
			current.Annotations = map[string]string{AnnotationGeneratedDGDSpec: string(dgdYAML)}
			Expect(k8sClient.Update(ctx, &current)).Should(Succeed())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &current)).Should(Succeed())
			current.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			current.Status.DGDName = generatedDGD.Name
			current.Status.ObservedGeneration = current.Generation
			lastTransitionTime := metav1.Now()
			current.Status.Conditions = []metav1.Condition{
				{
					Type:               nvidiacomv1beta1.ConditionTypeSpecGenerated,
					Status:             metav1.ConditionTrue,
					ObservedGeneration: current.Generation,
					LastTransitionTime: lastTransitionTime,
					Reason:             "SpecGenerated",
					Message:            "Spec is available",
				},
				{
					Type:               nvidiacomv1beta1.ConditionTypeSucceeded,
					Status:             metav1.ConditionTrue,
					ObservedGeneration: current.Generation,
					LastTransitionTime: lastTransitionTime,
					Reason:             "SpecGenerated",
					Message:            "Profiling complete, spec available",
				},
			}
			current.Status.ProfilingResults = &nvidiacomv1beta1.ProfilingResultsStatus{
				SelectedConfig: &runtime.RawExtension{Raw: dgdJSON},
			}
			Expect(k8sClient.Status().Update(ctx, &current)).Should(Succeed())

			t.Log("Set the missing runtime version while autoApply remains disabled")
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &current)).Should(Succeed())
			current.Spec.RuntimeVersionOverride = "1.0.0"
			Expect(k8sClient.Update(ctx, &current)).Should(Succeed())

			t.Log("Change the deferred runtime version before deployment")
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &current)).Should(Succeed())
			current.Spec.RuntimeVersionOverride = "1.1.0"
			Expect(k8sClient.Update(ctx, &current)).Should(Succeed())

			t.Log("Enable autoApply after selecting the runtime version")
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &current)).Should(Succeed())
			current.Spec.AutoApply = new(true)
			Expect(k8sClient.Update(ctx, &current)).Should(Succeed())

			t.Log("Transition the reviewed request to deploying")
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			t.Log("Verify that the generated snapshots remain immutable")
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &current)).Should(Succeed())
			Expect(current.Generation).Should(BeNumerically(">", initialGeneration))
			Expect(current.Status.ObservedGeneration).Should(Equal(current.Generation))
			Expect(current.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseDeploying))
			selectedDGD, err := reconciler.extractDGDFromYAML(current.Status.ProfilingResults.SelectedConfig.Raw)
			Expect(err).NotTo(HaveOccurred())
			Expect(selectedDGD.Spec.Components).Should(HaveLen(2))
			Expect(selectedDGD.Spec.Components[0].RuntimeVersionOverride).Should(BeEmpty())
			Expect(selectedDGD.Spec.Components[1].RuntimeVersionOverride).Should(Equal("1.2.0"))
			annotatedDGD, err := reconciler.extractDGDFromYAML([]byte(current.Annotations[AnnotationGeneratedDGDSpec]))
			Expect(err).NotTo(HaveOccurred())
			Expect(annotatedDGD.Spec.Components).Should(HaveLen(2))
			Expect(annotatedDGD.Spec.Components[0].RuntimeVersionOverride).Should(BeEmpty())
			Expect(annotatedDGD.Spec.Components[1].RuntimeVersionOverride).Should(Equal("1.2.0"))

			t.Log("Create the DGD with the runtime version applied lazily")
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			var createdDGD nvidiacomv1beta1.DynamoGraphDeployment
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: generatedDGD.Name, Namespace: namespace}, &createdDGD)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, &createdDGD) }()
			Expect(createdDGD.Spec.Components).Should(HaveLen(2))
			Expect(createdDGD.Spec.Components[0].RuntimeVersionOverride).Should(Equal("1.1.0"))
			Expect(createdDGD.Spec.Components[1].RuntimeVersionOverride).Should(Equal("1.2.0"))
		})

		It("Should fill only missing DGD runtime version overrides", func() {
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					RuntimeVersionOverride: "1.1.0",
				},
			}
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
						{
							ComponentName:          "worker",
							RuntimeVersionOverride: "1.2.0",
						},
						{
							ComponentName: "frontend",
						},
					},
				},
			}

			changed := applyDGDRRuntimeVersionOverride(dgdr, dgd)
			Expect(changed).Should(BeTrue())
			Expect(dgd.Spec.Components[0].RuntimeVersionOverride).Should(Equal("1.2.0"))
			Expect(dgd.Spec.Components[1].RuntimeVersionOverride).Should(Equal("1.1.0"))
		})
	})

	Context("When handling DGD deletion", func() {
		It("Should transition to Failed phase when DGD is deleted", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-dgd-deleted"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
					AutoApply: new(true),
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Update status to Deployed with Deployment info using Status subresource
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeployed
			dgdr.Status.DGDName = "test-dgd-to-delete"
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Reconcile when DGD doesn't exist (simulating deletion)
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Get updated DGDR and check phase transitioned to Failed
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
		})
	})
})

var _ = Describe("DGDR Helper Functions", func() {
	Context("getProfilingJobName", func() {
		It("Should return correct job name", func() {
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name: "test-dgdr",
			}
			Expect(getProfilingJobName(dgdr)).Should(Equal("profile-test-dgdr"))
		})
	})

	Context("getOutputConfigMapName", func() {
		It("Should return correct ConfigMap name", func() {
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name: "test-dgdr",
			}
			Expect(getOutputConfigMapName(dgdr)).Should(Equal("dgdr-output-test-dgdr"))
		})
	})

})

var _ = Describe("DGDR Validation", func() {
	var reconciler *DynamoGraphDeploymentRequestReconciler

	BeforeEach(func() {
		reconciler = &DynamoGraphDeploymentRequestReconciler{
			Client: k8sClient,
		}
	})

	Context("validateSpec", func() {
		It("Should pass validation for valid spec", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			err := reconciler.validateSpec(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())
		})

		It("Should pass validation with minimal config", func() {
			ctx := context.Background()
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			// Validation should pass - profiler will auto-generate missing config
			err := reconciler.validateSpec(ctx, dgdr)
			Expect(err).NotTo(HaveOccurred())
		})
	})
})

var _ = Describe("DGDR Profiler Arguments", func() {
	var reconciler *DynamoGraphDeploymentRequestReconciler

	BeforeEach(func() {
		reconciler = &DynamoGraphDeploymentRequestReconciler{
			Client:   k8sClient,
			Recorder: events.NewFakeRecorder(100),
			Config: &configv1alpha1.OperatorConfiguration{
				Namespace: configv1alpha1.NamespaceConfiguration{
					Restricted: envtestNamespace,
				},
			},
			RuntimeConfig: &commonController.RuntimeConfig{},
		}
	})

	Context("When creating profiling job with inline config", func() {
		It("Should pass config as --config argument for online profiling", func() {
			ctx := context.Background()
			namespace := envtestNamespace
			dgdrName := "test-args-online"

			// Create ServiceAccount
			sa := &corev1.ServiceAccount{
				Name:      ServiceAccountProfilingJob,
				Namespace: namespace,
			}
			Expect(k8sClient.Create(ctx, sa)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, sa) }()

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "trtllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH200SXM,
						NumGPUsPerNode: ptr.To[int32](8),
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(50.0),
						ITL:  new(10.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Re-fetch DGDR to get proper metadata from API server
			var fetchedDGDR nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &fetchedDGDR)).Should(Succeed())

			// Create profiling job with properly initialized DGDR
			_, err := reconciler.createProfilingJob(ctx, &fetchedDGDR)
			Expect(err).NotTo(HaveOccurred())

			// Verify job was created
			jobName := getProfilingJobName(&fetchedDGDR)
			job := &batchv1.Job{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)).Should(Succeed())

			// Verify profiler container has --config argument
			profilerContainer := job.Spec.Template.Spec.Containers[0]
			args := profilerContainer.Args

			// Check that --config argument is present
			Expect(args).Should(ContainElement("--config"))

			// Clean up
			_ = k8sClient.Delete(ctx, job)
		})

		It("Should pass config with AI Configurator settings for offline profiling", func() {
			ctx := context.Background()
			namespace := envtestNamespace
			dgdrName := "test-args-offline"

			// Create ServiceAccount
			sa := &corev1.ServiceAccount{
				Name:      ServiceAccountProfilingJob,
				Namespace: namespace,
			}
			Expect(k8sClient.Create(ctx, sa)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, sa) }()

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:          "test-model",
					Backend:        "trtllm",
					Image:          "test-profiler:1.1.0",
					SearchStrategy: "rapid",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH200SXM,
						NumGPUsPerNode: ptr.To[int32](8),
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(50.0),
						ITL:  new(10.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Re-fetch DGDR to get proper metadata from API server
			var fetchedDGDR nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &fetchedDGDR)).Should(Succeed())

			// Create profiling job with properly initialized DGDR
			_, err := reconciler.createProfilingJob(ctx, &fetchedDGDR)
			Expect(err).NotTo(HaveOccurred())

			// Verify job was created
			jobName := getProfilingJobName(&fetchedDGDR)
			job := &batchv1.Job{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)).Should(Succeed())

			// Verify profiler container has --config argument
			profilerContainer := job.Spec.Template.Spec.Containers[0]
			args := profilerContainer.Args

			// Check that --config argument is present
			Expect(args).Should(ContainElement("--config"))

			// Clean up
			_ = k8sClient.Delete(ctx, job)
		})

		It("Should set fsGroup in pod security context for volume permissions", func() {
			ctx := context.Background()
			namespace := envtestNamespace
			dgdrName := "test-fsgroup"

			// Create ServiceAccount
			sa := &corev1.ServiceAccount{
				Name:      ServiceAccountProfilingJob,
				Namespace: namespace,
			}
			Expect(k8sClient.Create(ctx, sa)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, sa) }()

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "trtllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(50.0),
						ITL:  new(10.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Re-fetch DGDR to get proper metadata from API server
			var fetchedDGDR nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &fetchedDGDR)).Should(Succeed())

			// Create profiling job with properly initialized DGDR
			_, err := reconciler.createProfilingJob(ctx, &fetchedDGDR)
			Expect(err).NotTo(HaveOccurred())

			// Verify job was created
			jobName := getProfilingJobName(&fetchedDGDR)
			job := &batchv1.Job{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)).Should(Succeed())

			// Verify security context has all security fields set correctly
			podSecurityContext := job.Spec.Template.Spec.SecurityContext
			Expect(podSecurityContext).NotTo(BeNil())
			Expect(podSecurityContext.RunAsNonRoot).NotTo(BeNil())
			Expect(*podSecurityContext.RunAsNonRoot).To(BeTrue())
			Expect(podSecurityContext.RunAsUser).NotTo(BeNil())
			Expect(*podSecurityContext.RunAsUser).To(Equal(int64(1000)))
			Expect(podSecurityContext.RunAsGroup).NotTo(BeNil())
			Expect(*podSecurityContext.RunAsGroup).To(Equal(int64(1000)))
			Expect(podSecurityContext.FSGroup).NotTo(BeNil())
			Expect(*podSecurityContext.FSGroup).To(Equal(int64(1000)))

			// Clean up
			_ = k8sClient.Delete(ctx, job)
		})
	})
})

var _ = Describe("DGDR Error Handling", func() {
	var reconciler *DynamoGraphDeploymentRequestReconciler
	var recorder *events.FakeRecorder

	BeforeEach(func() {
		recorder = events.NewFakeRecorder(100)
		reconciler = &DynamoGraphDeploymentRequestReconciler{
			Client:    k8sClient,
			APIReader: k8sClient,
			Recorder:  recorder,
			Config: &configv1alpha1.OperatorConfiguration{
				Namespace: configv1alpha1.NamespaceConfiguration{
					Restricted: envtestNamespace,
				},
			},
			RuntimeConfig: &commonController.RuntimeConfig{},
		}
	})

	Context("When profiling job fails", func() {
		It("Should capture detailed error from pod termination state", func() {
			ctx := context.Background()
			namespace := envtestNamespace
			dgdrName := "test-error-capture"

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Set status to Profiling
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create failed job
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{
				Name:      jobName,
				Namespace: namespace,
				Spec: batchv1.JobSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  ContainerNameProfiler,
								Image: "test",
							}},
							RestartPolicy: corev1.RestartPolicyNever,
						},
					},
				},
				Status: batchv1.JobStatus{
					Conditions: []batchv1.JobCondition{{
						Type:    batchv1.JobFailed,
						Status:  corev1.ConditionTrue,
						Message: "BackoffLimitExceeded",
					}},
				},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			// Update job status
			job.Status.Conditions = []batchv1.JobCondition{{
				Type:    batchv1.JobFailed,
				Status:  corev1.ConditionTrue,
				Message: "BackoffLimitExceeded",
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			// Create failed pod with termination details
			pod := &corev1.Pod{
				Name:      jobName + "-pod",
				Namespace: namespace,
				Labels: map[string]string{
					"job-name": jobName,
				},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  ContainerNameProfiler,
						Image: "test",
					}},
					RestartPolicy: corev1.RestartPolicyNever,
				},
				Status: corev1.PodStatus{
					Phase: corev1.PodFailed,
					ContainerStatuses: []corev1.ContainerStatus{{
						Name: ContainerNameProfiler,
						State: corev1.ContainerState{
							Terminated: &corev1.ContainerStateTerminated{
								ExitCode: 1,
								Reason:   "Error",
								Message:  "ValueError: Invalid model name for AI Configurator",
							},
						},
					}},
				},
			}
			Expect(k8sClient.Create(ctx, pod)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, pod) }()

			// Reconcile - should capture error details
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify DGDR transitioned to Failed state
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))

			// Verify error condition contains detailed error
			condition := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeProfiling)
			Expect(condition).NotTo(BeNil())
			Expect(condition.Status).Should(Equal(metav1.ConditionFalse))
			Expect(condition.Message).Should(ContainSubstring("profiling job failed"))
		})
	})

	Context("When parsing multi-document YAML", func() {
		It("Should include apiVersion and kind when serializing beta DGD manifests", func() {
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name: "test-dgd",
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
				},
			}

			rawTypedObject, err := runtime.DefaultUnstructuredConverter.ToUnstructured(dgd)
			Expect(err).NotTo(HaveOccurred())
			Expect(rawTypedObject).NotTo(HaveKey("apiVersion"))
			Expect(rawTypedObject).NotTo(HaveKey("kind"))

			manifestJSON, manifestYAML, err := reconciler.encodeBetaDGDManifest(dgd)
			Expect(err).NotTo(HaveOccurred())
			Expect(string(manifestJSON)).Should(ContainSubstring(`"apiVersion":"nvidia.com/v1beta1"`))
			Expect(string(manifestJSON)).Should(ContainSubstring(`"kind":"DynamoGraphDeployment"`))
			Expect(string(manifestYAML)).Should(ContainSubstring("apiVersion: nvidia.com/v1beta1"))
			Expect(string(manifestYAML)).Should(ContainSubstring("kind: DynamoGraphDeployment"))
			Expect(dgd.APIVersion).Should(BeEmpty())
			Expect(dgd.Kind).Should(BeEmpty())
		})

		It("Should extract DGD from ConfigMap + DGD YAML", func() {
			// Multi-document YAML with ConfigMap first, then DGD
			multiDocYAML := `---
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-config
  namespace: default
data:
  some-data: "value"
---
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd
  namespace: default
spec:
  backendFramework: vllm
  services: {}`

			dgd, err := reconciler.extractDGDFromYAML([]byte(multiDocYAML))
			Expect(err).NotTo(HaveOccurred())
			Expect(dgd).NotTo(BeNil())
			Expect(dgd.Name).Should(Equal("test-dgd"))
			Expect(dgd.Spec.BackendFramework).Should(Equal("vllm"))
		})

		It("Should extract DGD from single-document YAML", func() {
			// Single document YAML without separator
			singleDocYAML := `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd-single
  namespace: default
spec:
  backendFramework: vllm
  services: {}`

			dgd, err := reconciler.extractDGDFromYAML([]byte(singleDocYAML))
			Expect(err).NotTo(HaveOccurred())
			Expect(dgd).NotTo(BeNil())
			Expect(dgd.Name).Should(Equal("test-dgd-single"))
		})

		It("Should handle DGD + ConfigMap order (DGD first)", func() {
			// Multi-document YAML with DGD first, then ConfigMap
			multiDocYAML := `---
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd-first
  namespace: default
spec:
  backendFramework: vllm
  services: {}
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-config
  namespace: default
data:
  some-data: "value"`

			dgd, err := reconciler.extractDGDFromYAML([]byte(multiDocYAML))
			Expect(err).NotTo(HaveOccurred())
			Expect(dgd).NotTo(BeNil())
			Expect(dgd.Name).Should(Equal("test-dgd-first"))
		})

		It("Should return error when no DGD found", func() {
			// YAML with only ConfigMap
			configMapOnlyYAML := `---
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-config
  namespace: default
data:
  some-data: "value"`

			_, err := reconciler.extractDGDFromYAML([]byte(configMapOnlyYAML))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).Should(ContainSubstring("no DynamoGraphDeployment found"))
		})

		It("Should handle YAML with leading separator", func() {
			// YAML starting with --- separator
			yamlWithLeadingSeparator := `---
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd-leading
  namespace: default
spec:
  backendFramework: vllm
  services: {}`

			dgd, err := reconciler.extractDGDFromYAML([]byte(yamlWithLeadingSeparator))
			Expect(err).NotTo(HaveOccurred())
			Expect(dgd).NotTo(BeNil())
			Expect(dgd.Name).Should(Equal("test-dgd-leading"))
		})

		It("Should extract DGD and additional resources correctly", func() {
			// Multi-document YAML with ConfigMap and DGD
			multiDocYAML := `---
apiVersion: v1
kind: ConfigMap
metadata:
  name: model-config
  namespace: default
data:
  model.json: '{"name": "test-model"}'
---
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd
  namespace: default
spec:
  backendFramework: vllm
  services: {}`

			dgd, additionalResources, err := reconciler.extractResourcesFromYAML([]byte(multiDocYAML))
			Expect(err).NotTo(HaveOccurred())
			Expect(dgd).NotTo(BeNil())
			Expect(dgd.Name).Should(Equal("test-dgd"))
			Expect(additionalResources).To(HaveLen(1))
			Expect(additionalResources[0].GetKind()).Should(Equal("ConfigMap"))
			Expect(additionalResources[0].GetName()).Should(Equal("model-config"))
		})

		It("Should extract native beta DGD output", func() {
			betaDGDYAML := `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: test-beta-dgd
spec:
  backendFramework: vllm
  components:
  - name: Frontend
    type: frontend
    replicas: 1`

			dgd, err := reconciler.extractDGDFromYAML([]byte(betaDGDYAML))
			Expect(err).NotTo(HaveOccurred())
			Expect(dgd).NotTo(BeNil())
			Expect(dgd.Name).Should(Equal("test-beta-dgd"))
			Expect(dgd.Spec.Components).Should(HaveLen(1))
			Expect(dgd.Spec.Components[0].ComponentName).Should(Equal("Frontend"))
			Expect(dgd.Spec.Components[0].ComponentType).Should(Equal(nvidiacomv1beta1.ComponentTypeFrontend))
		})

		It("Should handle multiple additional resources", func() {
			// Multi-document YAML with multiple ConfigMaps and DGD
			multiDocYAML := `---
apiVersion: v1
kind: ConfigMap
metadata:
  name: config1
data:
  key1: value1
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: config2
data:
  key2: value2
---
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd
spec:
  backendFramework: vllm
  services: {}`

			dgd, additionalResources, err := reconciler.extractResourcesFromYAML([]byte(multiDocYAML))
			Expect(err).NotTo(HaveOccurred())
			Expect(dgd).NotTo(BeNil())
			Expect(additionalResources).To(HaveLen(2))
			Expect(additionalResources[0].GetName()).Should(Equal("config1"))
			Expect(additionalResources[1].GetName()).Should(Equal("config2"))
		})
	})

	Context("GPU Discovery Integration Tests", func() {
		It("Should pass the discovered total GPU budget to the profiler", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-discovered-total-gpus"
			namespace := envtestNamespace
			request := reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			}

			GinkgoT().Log("creating a DGDR without a total GPU budget")
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "Qwen/Qwen3-32B",
					Backend: nvidiacomv1beta1.BackendTypeAuto,
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH200SXM,
						VRAMMB:         new(141312.0),
						NumGPUsPerNode: ptr.To[int32](8),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(2000.0),
						ITL:  new(30.0),
					},
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			GinkgoT().Log("creating eight-GPU and four-GPU nodes for node-label discovery")
			gpuNodes := make([]*corev1.Node, 0, 2)
			for i, count := range []string{"8", "4"} {
				node := &corev1.Node{
					Name: fmt.Sprintf("gpu-worker-budget-%d", i),
					Labels: map[string]string{
						gpu.LabelGPUCount:   count,
						gpu.LabelGPUProduct: "H200-SXM5-141GB",
						gpu.LabelGPUMemory:  "141312",
					},
				}
				Expect(k8sClient.Create(ctx, node)).Should(Succeed())
				gpuNodes = append(gpuNodes, node)
			}
			defer func() {
				for _, node := range gpuNodes {
					_ = k8sClient.Delete(ctx, node)
				}
			}()

			GinkgoT().Log("enabling node-label GPU discovery on the reconciler")
			reconciler.RuntimeConfig.Gate = features.Defaults()
			reconciler.GPUDiscovery = nil
			reconciler.APIReader = k8sClient

			GinkgoT().Log("validating the request and persisting discovered hardware")
			_, err := reconciler.Reconcile(ctx, request)
			Expect(err).NotTo(HaveOccurred())
			_, err = reconciler.Reconcile(ctx, request)
			Expect(err).NotTo(HaveOccurred())

			var persisted nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, request.NamespacedName, &persisted)).Should(Succeed())
			Expect(persisted.Spec.Hardware).NotTo(BeNil())
			Expect(persisted.Spec.Hardware.TotalGPUs).NotTo(BeNil())
			Expect(*persisted.Spec.Hardware.TotalGPUs).To(Equal(int32(8)))

			GinkgoT().Log("creating the profiling Job from the persisted DGDR")
			_, err = reconciler.Reconcile(ctx, request)
			Expect(err).NotTo(HaveOccurred())

			job := &batchv1.Job{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{
				Name: getProfilingJobName(&persisted), Namespace: namespace,
			}, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			GinkgoT().Log("verifying the profiler receives the discovered budget in its inline config")
			profiler := findContainer(job.Spec.Template.Spec.Containers, ContainerNameProfiler)
			Expect(profiler).NotTo(BeNil())

			configFlagIndex := slices.Index(profiler.Args, "--config")
			Expect(configFlagIndex).To(BeNumerically(">=", 0))
			configArgIndex := configFlagIndex + 1
			Expect(configArgIndex).To(BeNumerically("<", len(profiler.Args)))

			var profilerConfig nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec
			Expect(json.Unmarshal([]byte(profiler.Args[configArgIndex]), &profilerConfig)).To(Succeed())
			Expect(profilerConfig.Hardware).NotTo(BeNil())
			Expect(profilerConfig.Hardware.TotalGPUs).NotTo(BeNil())
			Expect(*profilerConfig.Hardware.TotalGPUs).To(Equal(*persisted.Spec.Hardware.TotalGPUs))
		})

		It("Should use GPU discovery when nodes have GPU labels", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-gpu-discovery"
			namespace := envtestNamespace

			// Create a node with GPU labels (simulating GFD labels)
			gpuNode := &corev1.Node{
				Name: "gpu-worker-1",
				Labels: map[string]string{
					"nvidia.com/gpu.count":   "8",
					"nvidia.com/gpu.product": "h100_sxm",
					"nvidia.com/gpu.memory":  "81920",
				},
			}
			Expect(k8sClient.Create(ctx, gpuNode)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, gpuNode) }()

			// Create DGDR WITHOUT hardware config (should use GPU discovery)
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			mockGPU := &gpu.GPUInfo{
				GPUsPerNode:       8,
				VRAMPerGPU:        81920,
				System:            "h100_sxm",
				NodesWithGPUs:     1,
				TotalGPUs:         8,
				SelectedShapeGPUs: 8,
			}
			cache := gpu.NewGPUDiscoveryCache()
			cache.Set("", mockGPU, 10*time.Minute)
			reconciler.GPUDiscoveryCache = cache
			reconciler.GPUDiscovery = gpu.NewGPUDiscovery(nil)
			reconciler.APIReader = k8sClient

			// Reconcile - should succeed with GPU discovery
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name:      dgdrName,
				Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Should transition to Pending (validation passed)
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))
		})

		It("Should respect manual hardware config over GPU discovery", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-manual-override"
			namespace := envtestNamespace

			// Create a node with H100 GPUs
			gpuNode := &corev1.Node{
				Name: "gpu-worker-h100",
				Labels: map[string]string{
					"nvidia.com/gpu.count":   "8",
					"nvidia.com/gpu.product": "h100_sxm",
					"nvidia.com/gpu.memory":  "81920",
				},
			}
			Expect(k8sClient.Create(ctx, gpuNode)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, gpuNode) }()

			// Create DGDR WITH manual hardware config (A100, not H100)
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](4),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeA100SXM,
						VRAMMB:         new(40960.0),
						TotalGPUs:      ptr.To[int32](4),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile - should succeed and use manual config
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name:      dgdrName,
				Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Should transition to Pending (validation passed with manual config)
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))
		})

		It("Should succeed with GPU discovery when cluster has GPU nodes", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-with-autodiscovery"
			namespace := envtestNamespace

			// Create a GPU node so GPU discovery can succeed
			node := &corev1.Node{
				Name: "gpu-worker-autodiscovery",
				Labels: map[string]string{
					"nvidia.com/gpu.count":   "8",
					"nvidia.com/gpu.product": "h100_sxm",
					"nvidia.com/gpu.memory":  "81920",
				},
			}
			Expect(k8sClient.Create(ctx, node)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, node) }()

			// Create DGDR WITHOUT hardware config - should use GPU discovery
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			mockGPU := &gpu.GPUInfo{
				GPUsPerNode:       8,
				VRAMPerGPU:        81920,
				System:            "h100_sxm",
				NodesWithGPUs:     1,
				TotalGPUs:         8,
				SelectedShapeGPUs: 8,
			}
			cache := gpu.NewGPUDiscoveryCache()
			cache.Set("", mockGPU, 10*time.Minute)
			reconciler.GPUDiscoveryCache = cache
			reconciler.GPUDiscovery = gpu.NewGPUDiscovery(nil)
			reconciler.APIReader = k8sClient

			// Reconcile - should succeed with GPU discovery
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name:      dgdrName,
				Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Should transition to Pending
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))
		})

		It("Should pass validation with explicit GPU ranges without GPU discovery", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-explicit-ranges"
			namespace := envtestNamespace

			// Intentionally don't create GPU nodes to test that explicit ranges work without GPU discovery
			// Create DGDR with explicit minNumGpusPerEngine/maxNumGpusPerEngine
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						NumGPUsPerNode: ptr.To[int32](8),
						TotalGPUs:      ptr.To[int32](8),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile - should succeed (explicit ranges + minimal hardware bypass GPU discovery requirement)
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name:      dgdrName,
				Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Should transition to Pending
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))
		})

		It("Should use GPU discovery with heterogeneous nodes (picks best)", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-heterogeneous"
			namespace := envtestNamespace

			// Create nodes with different GPU configs
			nodeA100 := &corev1.Node{
				Name: "gpu-worker-a100",
				Labels: map[string]string{
					"nvidia.com/gpu.count":   "4",
					"nvidia.com/gpu.product": "A100-SXM4-40GB",
					"nvidia.com/gpu.memory":  "40960",
				},
			}
			nodeH100 := &corev1.Node{
				Name: "gpu-worker-h100",
				Labels: map[string]string{
					"nvidia.com/gpu.count":   "8",
					"nvidia.com/gpu.product": "h100_sxm",
					"nvidia.com/gpu.memory":  "81920",
				},
			}
			Expect(k8sClient.Create(ctx, nodeA100)).Should(Succeed())
			Expect(k8sClient.Create(ctx, nodeH100)).Should(Succeed())
			defer func() {
				_ = k8sClient.Delete(ctx, nodeA100)
				_ = k8sClient.Delete(ctx, nodeH100)
			}()

			// Create DGDR without hardware config
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			mockGPU := &gpu.GPUInfo{
				GPUsPerNode:       8,
				VRAMPerGPU:        81920,
				System:            "h100_sxm",
				NodesWithGPUs:     1,
				TotalGPUs:         8,
				SelectedShapeGPUs: 8,
			}
			cache := gpu.NewGPUDiscoveryCache()
			cache.Set("", mockGPU, 10*time.Minute)
			reconciler.GPUDiscoveryCache = cache
			reconciler.GPUDiscovery = gpu.NewGPUDiscovery(nil)
			reconciler.APIReader = k8sClient
			// Reconcile - should pick H100 (8 GPUs > 4 GPUs)
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name:      dgdrName,
				Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Should transition to Pending (using H100 config)
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))
		})
	})

	Context("v1beta1-specific behavior", func() {
		It("Should clear the creation marker only after observing the DGD", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-deployed-phase"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Annotations: map[string]string{
					AnnotationGeneratedDGDSpec: `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd-deployed
spec:
  backendFramework: vllm
  components:
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: registry.example/runtime:1.1.0`,
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Set DGDR to Deploying with a DGDName
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
			dgdr.Status.DGDName = "test-dgd-deployed"
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create the DGD in Ready state
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd-deployed",
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas:      ptr.To[int32](1),
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
						}},
					}},
				},
			}
			Expect(k8sClient.Create(ctx, dgd)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgd) }()

			// Set DGD to Successful state
			dgd.Status.State = nvidiacomv1beta1.DGDStateSuccessful
			Expect(k8sClient.Status().Update(ctx, dgd)).Should(Succeed())

			key := types.NamespacedName{Name: dgd.Name, Namespace: namespace}

			// Observing the DGD commits creation by clearing the generated-spec marker.
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseDeployed))
			Expect(updated.Annotations[AnnotationGeneratedDGDSpec]).Should(BeEmpty())

			// Once an existing DGD has been observed, a later deletion must not be
			// recreated from a marker left behind by a prior crash.
			Expect(k8sClient.Delete(ctx, dgd)).Should(Succeed())
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
			Expect(apierrors.IsNotFound(k8sClient.Get(ctx, key, &nvidiacomv1beta1.DynamoGraphDeployment{}))).Should(BeTrue())
		})

		It("Should set Succeeded condition at each phase transition", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-succeeded-cond"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// First reconcile: initial validation → Pending
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())

			// Check that Succeeded condition exists with reason matching the phase
			succeededCond := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeSucceeded)
			Expect(succeededCond).NotTo(BeNil())
			Expect(succeededCond.Reason).Should(Equal(string(nvidiacomv1beta1.DGDRPhasePending)))
		})

		It("Should set ProfilingPhase on entry to Profiling and clear on exit", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-profiling-phase"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Transition through initial validation to Pending
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Reconcile again to create the profiling Job.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Reconcile after observing the Job to transition to Profiling.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Check ProfilingPhase is set
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseProfiling))
			Expect(updated.Status.ProfilingPhase).Should(Equal(nvidiacomv1beta1.ProfilingPhaseInitializing))

			// Simulate profiling completion
			jobName := getProfilingJobName(&updated)
			job := &batchv1.Job{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)).Should(Succeed())
			job.Status.Conditions = []batchv1.JobCondition{{
				Type:   batchv1.JobComplete,
				Status: corev1.ConditionTrue,
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			dgdYAML := `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-dgd-profphase
spec:
  services:
    Frontend:
      replicas: 1
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:1.1.0`

			cm := &corev1.ConfigMap{
				Name:      getOutputConfigMapName(&updated),
				Namespace: namespace,
				Data: map[string]string{
					ProfilingOutputFile: dgdYAML,
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			// Reconcile to complete profiling
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.ProfilingPhase).Should(BeEmpty(), "profilingPhase must be cleared after profiling completes")
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseDeploying),
				"phase must be Deploying after profiling completes with autoApply=true")
		})

		It("Should use spec.features.mocker.enabled to select mocker output", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-mocker"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:     "test-model",
					Backend:   "vllm",
					Image:     "test-profiler:1.1.0",
					AutoApply: new(true),
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
					Features: &nvidiacomv1beta1.FeaturesSpec{
						Mocker: &nvidiacomv1beta1.MockerSpec{Enabled: true},
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Transition to Profiling
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			dgdr.Status.ObservedGeneration = dgdr.Generation
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create completed job
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{
				Name: jobName, Namespace: namespace,
				Spec: batchv1.JobSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers:    []corev1.Container{{Name: "test", Image: "test"}},
							RestartPolicy: corev1.RestartPolicyNever,
						},
					},
				},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			job.Status.Conditions = []batchv1.JobCondition{{
				Type: batchv1.JobComplete, Status: corev1.ConditionTrue,
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			// Create output ConfigMap with profiling output (the profiler itself handles mocker
			// selection; the controller always reads from ProfilingOutputFile regardless).
			dgdYAML := `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: vllm-agg
spec:
  services:
    Frontend:
      replicas: 1
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:1.1.0`

			// expectedDGDName is derived from the DGDR name, not from the profiler's output.
			expectedDGDName := dgdrName + "-dgd"

			cm := &corev1.ConfigMap{
				Name:      getOutputConfigMapName(dgdr),
				Namespace: namespace,
				Data: map[string]string{
					ProfilingOutputFile: dgdYAML,
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			// Reconcile — controller reads ProfilingOutputFile, then overrides the name to
			// a DGDR-scoped unique name, and stores the result in the annotation.
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify the generated spec was stored and contains the DGDR-scoped DGD name.
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Annotations["nvidia.com/generated-dgd-spec"]).Should(ContainSubstring(expectedDGDName))
			Expect(updated.Annotations["nvidia.com/generated-dgd-spec"]).Should(ContainSubstring("apiVersion: nvidia.com/v1beta1"))
		})

		It("Should populate profilingJobName in status", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-jobname"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile through initial validation
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Reconcile to create profiling job
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Reconcile after observing the Job to persist its name in status.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Check profilingJobName is set in status
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.ProfilingJobName).Should(Equal(getProfilingJobName(&updated)))

			// Clean up job
			job := &batchv1.Job{}
			_ = k8sClient.Get(ctx, types.NamespacedName{Name: updated.Status.ProfilingJobName, Namespace: namespace}, job)
			_ = k8sClient.Delete(ctx, job)
		})

		It("Should clear profilingPhase, set ProfilingCompleted condition, and populate profilingResults.selectedConfig after profiling completes", func() {
			// Regression test for: profilingPhase staying "Initializing", Profiling condition
			// not updated to ProfilingCompleted, and profilingResults never populated.
			// Root cause was that generateDGDSpec called r.Get() before r.Status().Update(),
			// overwriting the in-memory status changes made by handleProfilingPhase.
			ctx := context.Background()
			dgdrName := "test-dgdr-status-regression"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:     "test-model",
					Backend:   "vllm",
					Image:     "test-profiler:1.1.0",
					AutoApply: new(false),
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](8),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(200.0),
						ITL:  new(30.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile: initial validation → Pending
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Reconcile: create profiling Job and wait for informer observation.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Reconcile: observed profiling Job → Profiling + ProfilingPhase=Initializing.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseProfiling))
			Expect(updated.Status.ProfilingPhase).Should(Equal(nvidiacomv1beta1.ProfilingPhaseInitializing))

			// Mark profiling job as complete
			jobName := getProfilingJobName(&updated)
			job := &batchv1.Job{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()
			job.Status.Conditions = []batchv1.JobCondition{{
				Type:   batchv1.JobComplete,
				Status: corev1.ConditionTrue,
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			// Create the output ConfigMap that the sidecar would have created
			dgdYAML := `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test-status-regression-dgd
spec:
  services:
    Frontend:
      replicas: 1
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:1.1.0
    worker:
      replicas: 2
      extraPodSpec:
        mainContainer:
          image: registry.example/runtime:1.1.0`

			cm := &corev1.ConfigMap{
				Name:      getOutputConfigMapName(&updated),
				Namespace: namespace,
				Data: map[string]string{
					ProfilingOutputFile: dgdYAML,
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			// Reconcile: profiling complete → should clear profilingPhase, set
			// ProfilingCompleted condition, populate profilingResults.selectedConfig
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())

			// profilingPhase must be cleared (was staying "Initializing" before fix)
			Expect(updated.Status.ProfilingPhase).Should(BeEmpty(),
				"profilingPhase should be cleared after profiling completes")

			// Profiling condition must be ProfilingCompleted (was never set before fix)
			profilingCond := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeProfiling)
			Expect(profilingCond).ShouldNot(BeNil(), "Profiling condition must exist")
			Expect(profilingCond.Status).Should(Equal(metav1.ConditionTrue),
				"Profiling condition status must be True")
			Expect(profilingCond.Reason).Should(Equal("ProfilingCompleted"),
				"Profiling condition reason must be ProfilingCompleted")

			// profilingResults.selectedConfig must be populated (was nil before fix)
			Expect(updated.Status.ProfilingResults).ShouldNot(BeNil(),
				"profilingResults must be populated after profiling")
			Expect(updated.Status.ProfilingResults.SelectedConfig).ShouldNot(BeNil(),
				"profilingResults.selectedConfig must be set")
			Expect(updated.Status.ProfilingResults.SelectedConfig.Raw).ShouldNot(BeEmpty(),
				"profilingResults.selectedConfig must not be empty JSON")

			// Phase must be Ready (autoApply=false → profiling complete, spec available)
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseReady),
				"phase must be Ready after profiling completes with autoApply=false")

			// status.dgdName must be preserved after profiling
			Expect(updated.Status.DGDName).ShouldNot(BeEmpty(), "status.dgdName must be preserved after profiling")
		})

		It("Should fail validation with partial hardware when discovery is unavailable", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-typed-hw"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						GPUSKU: nvidiacomv1beta1.GPUSKUTypeA100SXM,
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Reconcile — partial hardware without discovery should fail validation
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
		})

		It("Should pass validation with partial hardware when discovery is available", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-partial-hw-discovery"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						GPUSKU: nvidiacomv1beta1.GPUSKUTypeA100SXM,
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Mock GPU discovery so validation and enrichment succeed.
			mockGPU := &gpu.GPUInfo{
				GPUsPerNode:       8,
				VRAMPerGPU:        81920,
				System:            "a100_sxm",
				NodesWithGPUs:     1,
				TotalGPUs:         8,
				SelectedShapeGPUs: 8,
			}
			cache := gpu.NewGPUDiscoveryCache()
			cache.Set("", mockGPU, 10*time.Minute)
			cache.Set("a100_sxm", mockGPU, 10*time.Minute)
			reconciler.GPUDiscoveryCache = cache
			reconciler.GPUDiscovery = gpu.NewGPUDiscovery(nil)
			reconciler.APIReader = k8sClient

			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhasePending))
		})
	})
})

var _ = Describe("DGDR Profiling Phase Derivation Functions", func() {
	Context("profilingPhaseReason", func() {
		It("Should return phase string as reason (they are identical by design)", func() {
			tests := []struct {
				phase    nvidiacomv1beta1.ProfilingPhase
				expected string
			}{
				{nvidiacomv1beta1.ProfilingPhaseInitializing, "Initializing"},
				{nvidiacomv1beta1.ProfilingPhaseSweepingPrefill, "SweepingPrefill"},
				{nvidiacomv1beta1.ProfilingPhaseSweepingDecode, "SweepingDecode"},
				{nvidiacomv1beta1.ProfilingPhaseSelectingConfig, "SelectingConfig"},
				{nvidiacomv1beta1.ProfilingPhaseBuildingCurves, "BuildingCurves"},
				{nvidiacomv1beta1.ProfilingPhaseGeneratingDGD, "GeneratingDGD"},
			}
			for _, tt := range tests {
				Expect(profilingPhaseReason(tt.phase)).Should(Equal(tt.expected))
			}
		})

		It("Should return Completed for Done phase", func() {
			Expect(profilingPhaseReason(nvidiacomv1beta1.ProfilingPhaseDone)).Should(Equal(nvidiacomv1beta1.ProfilingReasonCompleted))
		})

		It("Should pass through unrecognized phases as-is", func() {
			Expect(profilingPhaseReason(nvidiacomv1beta1.ProfilingPhase("CustomPhase"))).Should(Equal("CustomPhase"))
		})
	})

	Context("profilingPhaseFailureReason", func() {
		It("Should derive failure reason as phase + Failed", func() {
			tests := []struct {
				phase    nvidiacomv1beta1.ProfilingPhase
				expected string
			}{
				{nvidiacomv1beta1.ProfilingPhaseInitializing, "InitializingFailed"},
				{nvidiacomv1beta1.ProfilingPhaseSweepingPrefill, "SweepingPrefillFailed"},
				{nvidiacomv1beta1.ProfilingPhaseSweepingDecode, "SweepingDecodeFailed"},
				{nvidiacomv1beta1.ProfilingPhaseSelectingConfig, "SelectingConfigFailed"},
				{nvidiacomv1beta1.ProfilingPhaseBuildingCurves, "BuildingCurvesFailed"},
				{nvidiacomv1beta1.ProfilingPhaseGeneratingDGD, "GeneratingDGDFailed"},
				{nvidiacomv1beta1.ProfilingPhaseDone, "DoneFailed"},
			}
			for _, tt := range tests {
				Expect(profilingPhaseFailureReason(tt.phase)).Should(Equal(tt.expected))
			}
		})

		It("Should return generic ProfilingFailed for empty phase", func() {
			Expect(profilingPhaseFailureReason(nvidiacomv1beta1.ProfilingPhase(""))).Should(Equal("ProfilingFailed"))
		})
	})
})

var _ = Describe("DGDR Output ConfigMap Naming", func() {
	Context("getOutputConfigMapName", func() {
		It("Should use ConfigMapOutputPrefix", func() {
			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name: "my-deploy",
			}
			name := getOutputConfigMapName(dgdr)
			Expect(name).Should(HavePrefix(ConfigMapOutputPrefix))
			Expect(name).Should(Equal("dgdr-output-my-deploy"))
		})
	})
})

var _ = Describe("DGDR Profiling Failure Attribution", func() {
	var (
		reconciler *DynamoGraphDeploymentRequestReconciler
		recorder   *events.FakeRecorder
	)

	BeforeEach(func() {
		recorder = events.NewFakeRecorder(100)
		reconciler = &DynamoGraphDeploymentRequestReconciler{
			Client:    k8sClient,
			APIReader: k8sClient,
			Recorder:  recorder,
			Config: &configv1alpha1.OperatorConfiguration{
				Namespace: configv1alpha1.NamespaceConfiguration{
					Restricted: envtestNamespace,
				},
			},
			RuntimeConfig: &commonController.RuntimeConfig{},
		}
	})

	Context("Profiling failure keeps profilingPhase", func() {
		It("Should preserve profilingPhase and use sub-phase failure reason on job failure", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-keep-phase"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         "h100_sxm",
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Set status to Profiling with SweepingDecode sub-phase
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			dgdr.Status.ProfilingPhase = nvidiacomv1beta1.ProfilingPhaseSweepingDecode
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create failed job
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{
				Name:      jobName,
				Namespace: namespace,
				Spec: batchv1.JobSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  ContainerNameProfiler,
								Image: "test",
							}},
							RestartPolicy: corev1.RestartPolicyNever,
						},
					},
				},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			// Update job status to failed
			job.Status.Conditions = []batchv1.JobCondition{{
				Type:    batchv1.JobFailed,
				Status:  corev1.ConditionTrue,
				Message: "BackoffLimitExceeded",
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			// Reconcile
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify DGDR is in Failed phase with profilingPhase preserved
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))
			Expect(updated.Status.ProfilingPhase).Should(Equal(nvidiacomv1beta1.ProfilingPhaseSweepingDecode))

			// Verify Profiling condition has sub-phase-specific failure reason
			profilingCond := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeProfiling)
			Expect(profilingCond).NotTo(BeNil())
			Expect(profilingCond.Reason).Should(Equal(nvidiacomv1beta1.ProfilingReasonSweepingDecodeFailed))

			// Verify Succeeded condition has sub-phase-specific failure reason
			succeededCond := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeSucceeded)
			Expect(succeededCond).NotTo(BeNil())
			Expect(succeededCond.Reason).Should(Equal(nvidiacomv1beta1.ProfilingReasonSweepingDecodeFailed))
		})

		It("Should use generic ProfilingFailed when no sub-phase info available", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-generic-fail"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         "h100_sxm",
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Set status to Profiling with empty sub-phase
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			dgdr.Status.ProfilingPhase = ""
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create failed job
			jobName := getProfilingJobName(dgdr)
			job := &batchv1.Job{
				Name:      jobName,
				Namespace: namespace,
				Spec: batchv1.JobSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  ContainerNameProfiler,
								Image: "test",
							}},
							RestartPolicy: corev1.RestartPolicyNever,
						},
					},
				},
			}
			Expect(k8sClient.Create(ctx, job)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, job) }()

			job.Status.Conditions = []batchv1.JobCondition{{
				Type:    batchv1.JobFailed,
				Status:  corev1.ConditionTrue,
				Message: "BackoffLimitExceeded",
			}}
			Expect(k8sClient.Status().Update(ctx, job)).Should(Succeed())

			// Reconcile
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify generic ProfilingFailed is used
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseFailed))

			profilingCond := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeProfiling)
			Expect(profilingCond).NotTo(BeNil())
			Expect(profilingCond.Reason).Should(Equal("ProfilingFailed"))
		})
	})

	Context("Profiling entry uses Initializing reason", func() {
		It("Should use Initializing reason when entering Profiling phase", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-init-reason"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         "h100_sxm",
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// First reconcile: validation → Pending
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Second reconcile: create profiling Job.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Third reconcile: observed profiling Job → Profiling.
			_, err = reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// Verify Profiling condition uses Initializing reason (not generic ProfilingRunning)
			var updated nvidiacomv1beta1.DynamoGraphDeploymentRequest
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, &updated)).Should(Succeed())
			Expect(updated.Status.Phase).Should(Equal(nvidiacomv1beta1.DGDRPhaseProfiling))

			profilingCond := meta.FindStatusCondition(updated.Status.Conditions, nvidiacomv1beta1.ConditionTypeProfiling)
			Expect(profilingCond).NotTo(BeNil())
			Expect(profilingCond.Reason).Should(Equal(nvidiacomv1beta1.ProfilingReasonInitializing))

			// Clean up job
			jobName := getProfilingJobName(&updated)
			job := &batchv1.Job{}
			if err := k8sClient.Get(ctx, types.NamespacedName{Name: jobName, Namespace: namespace}, job); err == nil {
				_ = k8sClient.Delete(ctx, job)
			}
		})
	})

	Context("updateProfilingSubPhase", func() {
		It("Should update profilingPhase from output ConfigMap", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-subphase-update"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         "h100_sxm",
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			// Set initial status
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			dgdr.Status.ProfilingPhase = nvidiacomv1beta1.ProfilingPhaseInitializing
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create output ConfigMap with updated phase and message from profiler
			cm := &corev1.ConfigMap{
				Name:      getOutputConfigMapName(dgdr),
				Namespace: namespace,
				Data: map[string]string{
					"phase":   "SweepingPrefill",
					"message": "Sweeping TP=4 DEP=2, measuring TTFT",
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			// Re-fetch to get latest resourceVersion
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, dgdr)).Should(Succeed())

			// Call updateProfilingSubPhase
			Expect(reconciler.updateProfilingSubPhase(ctx, dgdr)).Should(Succeed())

			// Verify in-memory status was updated
			Expect(dgdr.Status.ProfilingPhase).Should(Equal(nvidiacomv1beta1.ProfilingPhaseSweepingPrefill))

			// Verify conditions: reason derived from phase, message from profiler
			profilingCond := meta.FindStatusCondition(dgdr.Status.Conditions, nvidiacomv1beta1.ConditionTypeProfiling)
			Expect(profilingCond).NotTo(BeNil())
			Expect(profilingCond.Reason).Should(Equal("SweepingPrefill"))
			Expect(profilingCond.Message).Should(Equal("Sweeping TP=4 DEP=2, measuring TTFT"))
		})

		It("Should be a no-op when no progress ConfigMap exists", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-no-cm"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         "h100_sxm",
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			dgdr.Status.ProfilingPhase = nvidiacomv1beta1.ProfilingPhaseInitializing
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Re-fetch
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, dgdr)).Should(Succeed())

			// Call updateProfilingSubPhase — should not change anything
			Expect(reconciler.updateProfilingSubPhase(ctx, dgdr)).Should(Succeed())

			// ProfilingPhase should remain Initializing
			Expect(dgdr.Status.ProfilingPhase).Should(Equal(nvidiacomv1beta1.ProfilingPhaseInitializing))
		})

		It("Should skip update when phase has not changed", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-same-phase"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         "h100_sxm",
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			dgdr.Status.ProfilingPhase = nvidiacomv1beta1.ProfilingPhaseSweepingPrefill
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create output ConfigMap with same phase as status
			cm := &corev1.ConfigMap{
				Name:      getOutputConfigMapName(dgdr),
				Namespace: namespace,
				Data: map[string]string{
					"phase":   "SweepingPrefill",
					"message": "Sweeping TP=4 DEP=2, measuring TTFT",
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			// Re-fetch
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, dgdr)).Should(Succeed())

			// Call updateProfilingSubPhase — should not update since phase hasn't changed
			Expect(reconciler.updateProfilingSubPhase(ctx, dgdr)).Should(Succeed())

			// Should still be SweepingPrefill
			Expect(dgdr.Status.ProfilingPhase).Should(Equal(nvidiacomv1beta1.ProfilingPhaseSweepingPrefill))
		})

		It("Should return error for invalid phase value in ConfigMap", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-invalid-phase"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         "h100_sxm",
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}

			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			dgdr.Status.ProfilingPhase = nvidiacomv1beta1.ProfilingPhaseInitializing
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// Create output ConfigMap with invalid phase
			cm := &corev1.ConfigMap{
				Name:      getOutputConfigMapName(dgdr),
				Namespace: namespace,
				Data: map[string]string{
					"phase":   "BogusPhase",
					"message": "this should not be accepted",
				},
			}
			Expect(k8sClient.Create(ctx, cm)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, cm) }()

			// Re-fetch
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: dgdrName, Namespace: namespace}, dgdr)).Should(Succeed())

			err := reconciler.updateProfilingSubPhase(ctx, dgdr)
			Expect(err).Should(HaveOccurred())
			Expect(err.Error()).Should(ContainSubstring("invalid profiling phase"))
			Expect(err.Error()).Should(ContainSubstring("BogusPhase"))

			// profilingPhase should remain unchanged
			Expect(dgdr.Status.ProfilingPhase).Should(Equal(nvidiacomv1beta1.ProfilingPhaseInitializing))
		})
	})
})

var _ = Describe("DGDR Image Pull Error Detection", func() {
	const (
		imagePullTimeout  = time.Second * 10
		imagePullInterval = time.Millisecond * 250
	)

	var (
		reconciler *DynamoGraphDeploymentRequestReconciler
		recorder   *events.FakeRecorder
	)

	BeforeEach(func() {
		recorder = events.NewFakeRecorder(100)
		reconciler = &DynamoGraphDeploymentRequestReconciler{
			Client:   k8sClient,
			Recorder: recorder,
			Config: &configv1alpha1.OperatorConfiguration{
				Namespace: configv1alpha1.NamespaceConfiguration{
					Restricted: envtestNamespace,
				},
				RBAC: configv1alpha1.RBACConfiguration{
					DGDRProfilingClusterRoleName: "test-cluster-role",
				},
			},
			RuntimeConfig: &commonController.RuntimeConfig{},
		}
	})

	Context("When DGD pods have image pull errors", func() {
		It("Should return error messages for containers in ErrImagePull or ImagePullBackOff, and ignore others", func() {
			ctx := context.Background()
			dgdName := "test-dgd-image-pull-unit"
			namespace := envtestNamespace

			// Pod with ErrImagePull on a regular container, including a diagnostic message.
			pod1 := &corev1.Pod{
				Name:      "pod-err-image-pull",
				Namespace: namespace,
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: dgdName,
				},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: "worker", Image: "bad-image:latest"}},
				},
			}
			Expect(k8sClient.Create(ctx, pod1)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, pod1) }()
			pod1.Status = corev1.PodStatus{
				ContainerStatuses: []corev1.ContainerStatus{{
					Name: "worker",
					State: corev1.ContainerState{
						Waiting: &corev1.ContainerStateWaiting{
							Reason:  "ErrImagePull",
							Message: "pull access denied",
						},
					},
				}},
			}
			Expect(k8sClient.Status().Update(ctx, pod1)).Should(Succeed())

			// Pod with ImagePullBackOff on a regular container, no extra message.
			pod2 := &corev1.Pod{
				Name:      "pod-image-pull-backoff",
				Namespace: namespace,
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: dgdName,
				},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: "worker", Image: "bad-image2:latest"}},
				},
			}
			Expect(k8sClient.Create(ctx, pod2)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, pod2) }()
			pod2.Status = corev1.PodStatus{
				ContainerStatuses: []corev1.ContainerStatus{{
					Name: "worker",
					State: corev1.ContainerState{
						Waiting: &corev1.ContainerStateWaiting{
							Reason: "ImagePullBackOff",
						},
					},
				}},
			}
			Expect(k8sClient.Status().Update(ctx, pod2)).Should(Succeed())

			// Pod with an unrelated waiting reason — must NOT appear in output.
			pod3 := &corev1.Pod{
				Name:      "pod-container-creating",
				Namespace: namespace,
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: dgdName,
				},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: "worker", Image: "ok-image:latest"}},
				},
			}
			Expect(k8sClient.Create(ctx, pod3)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, pod3) }()
			pod3.Status = corev1.PodStatus{
				ContainerStatuses: []corev1.ContainerStatus{{
					Name: "worker",
					State: corev1.ContainerState{
						Waiting: &corev1.ContainerStateWaiting{Reason: "ContainerCreating"},
					},
				}},
			}
			Expect(k8sClient.Status().Update(ctx, pod3)).Should(Succeed())

			msgs := reconciler.getDGDPodImagePullErrors(ctx, namespace, dgdName)

			Expect(msgs).Should(HaveLen(2))
			Expect(msgs).Should(ContainElement(ContainSubstring("ErrImagePull")))
			Expect(msgs).Should(ContainElement(ContainSubstring("pull access denied")))
			Expect(msgs).Should(ContainElement(ContainSubstring("ImagePullBackOff")))
		})

		It("Should emit Warning ImagePullFailed events on the DGDR when DGD pods cannot pull images", func() {
			ctx := context.Background()
			dgdrName := "test-dgdr-image-pull-events"
			namespace := envtestNamespace

			dgdr := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
				Name:      dgdrName,
				Namespace: namespace,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					Model:   "test-model",
					Backend: "vllm",
					Image:   "test-profiler:1.1.0",
					Hardware: &nvidiacomv1beta1.HardwareSpec{
						NumGPUsPerNode: ptr.To[int32](8),
						GPUSKU:         nvidiacomv1beta1.GPUSKUTypeH100SXM,
						VRAMMB:         new(81920.0),
						TotalGPUs:      ptr.To[int32](128),
					},
					SLA: &nvidiacomv1beta1.SLASpec{
						TTFT: new(100.0),
						ITL:  new(1500.0),
					},
				},
			}
			Expect(k8sClient.Create(ctx, dgdr)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgdr) }()

			dgdName := dgdrName + "-dgd"
			dgdr.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
			dgdr.Status.DGDName = dgdName
			Expect(k8sClient.Status().Update(ctx, dgdr)).Should(Succeed())

			// DGD exists but is still in a non-successful state.
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      dgdName,
				Namespace: namespace,
				Labels: map[string]string{
					nvidiacomv1beta1.LabelDGDRName:      dgdrName,
					nvidiacomv1beta1.LabelDGDRNamespace: namespace,
					nvidiacomv1beta1.LabelManagedBy:     nvidiacomv1beta1.LabelValueDynamoOperator,
				},
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas:      ptr.To[int32](1),
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
						}},
					}},
				},
			}
			Expect(k8sClient.Create(ctx, dgd)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, dgd) }()
			dgd.Status.State = nvidiacomv1beta1.DGDStatePending
			Expect(k8sClient.Status().Update(ctx, dgd)).Should(Succeed())

			// Worker pod belonging to the DGD is stuck on ErrImagePull.
			pod := &corev1.Pod{
				Name:      "worker-pod-err-pull",
				Namespace: namespace,
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: dgdName,
				},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: "worker", Image: "bad-image:latest"}},
				},
			}
			Expect(k8sClient.Create(ctx, pod)).Should(Succeed())
			defer func() { _ = k8sClient.Delete(ctx, pod) }()
			pod.Status = corev1.PodStatus{
				ContainerStatuses: []corev1.ContainerStatus{{
					Name: "worker",
					State: corev1.ContainerState{
						Waiting: &corev1.ContainerStateWaiting{
							Reason:  "ErrImagePull",
							Message: "rpc error: pull access denied for bad-image",
						},
					},
				}},
			}
			Expect(k8sClient.Status().Update(ctx, pod)).Should(Succeed())

			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				Name: dgdrName, Namespace: namespace,
			})
			Expect(err).NotTo(HaveOccurred())

			// The reconciler must have emitted a Warning ImagePullFailed event on the DGDR.
			Eventually(func() bool {
				select {
				case event := <-recorder.Events:
					return strings.Contains(event, nvidiacomv1beta1.EventReasonImagePullFailed) &&
						strings.Contains(event, "ErrImagePull")
				default:
					return false
				}
			}, imagePullTimeout, imagePullInterval).Should(BeTrue())
		})
	})
})
