//go:build clustertest

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/clusterenv"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"
)

func TestClusterFrontendDependencyStartup(t *testing.T) {
	dependencies := []struct {
		name       string
		port       int32
		healthPort int
		healthPath string
		command    []string
		args       []string
		retryLog   string
	}{
		{
			name: "nats", port: 4222, healthPort: 8222, healthPath: "/healthz",
			command:  []string{"/usr/local/bin/nats-server"},
			args:     []string{"-js", "-sd", "/data", "-p", "4222", "-m", "8222"},
			retryLog: "NATS not reachable yet; retrying startup connection",
		},
		{
			name: "etcd", port: 2379, healthPort: 2381, healthPath: "/health",
			command: []string{"/usr/local/bin/etcd/etcd"},
			args: []string{
				"--data-dir=/data",
				"--listen-client-urls=http://0.0.0.0:2379",
				"--advertise-client-urls=http://127.0.0.1:2379",
				"--listen-metrics-urls=http://0.0.0.0:2381",
			},
			retryLog: "etcd not reachable yet; retrying startup connection",
		},
	}
	for _, dependency := range dependencies {
		t.Run(dependency.name, func(t *testing.T) {
			t.Log("Create an isolated namespace and use the production planner image for all three processes")
			ctx := t.Context()
			image := clusterenv.RequireEnv(t, "DYNAMO_CLUSTERTEST_PROFILER_IMAGE")
			env := clusterTestEnv.RunT(t)
			kubeClient, err := kubernetes.NewForConfig(env.RESTConfig())
			require.NoError(t, err)
			frontendHTTPPort := 8000
			if dependency.name == "etcd" {
				frontendHTTPPort = 8080
			}

			t.Log("Mount the same local model metadata in the worker and frontend without model downloads")
			const modelPath = "/opt/dynamo/test-model"
			modelFiles := []string{"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}
			modelConfig := &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: "mock-model", Namespace: env.Namespace()},
				Data:       make(map[string]string, len(modelFiles)),
			}
			for _, name := range modelFiles {
				contents, err := os.ReadFile(filepath.Join("../../../../lib/frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct", name))
				require.NoError(t, err)
				modelConfig.Data[name] = string(contents)
			}
			require.NoError(t, env.Client().Create(ctx, modelConfig))

			t.Log("Create the dependency Service without a selector and start the dependency Pod")
			dependencyLabels := map[string]string{"app": dependency.name}
			dependencyService := &corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Name: dependency.name, Namespace: env.Namespace()},
				Spec: corev1.ServiceSpec{
					Ports: []corev1.ServicePort{{Name: dependency.name, Port: dependency.port, TargetPort: intstr.FromInt32(dependency.port)}},
				},
			}
			require.NoError(t, env.Client().Create(ctx, dependencyService))
			dependencyDeployment := &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Name: dependency.name, Namespace: env.Namespace()},
				Spec: appsv1.DeploymentSpec{
					Replicas: ptr.To(int32(1)),
					Selector: &metav1.LabelSelector{MatchLabels: dependencyLabels},
					Template: corev1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{Labels: dependencyLabels},
						Spec: corev1.PodSpec{
							TerminationGracePeriodSeconds: ptr.To(int64(5)),
							SecurityContext:               &corev1.PodSecurityContext{FSGroup: ptr.To(int64(1000))},
							Containers: []corev1.Container{{
								Name: dependency.name, Image: image, ImagePullPolicy: corev1.PullIfNotPresent,
								Command: dependency.command,
								Args:    dependency.args,
								Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{
									corev1.ResourceCPU: resource.MustParse("100m"), corev1.ResourceMemory: resource.MustParse("128Mi"),
								}},
								VolumeMounts: []corev1.VolumeMount{{Name: "data", MountPath: "/data"}},
								ReadinessProbe: &corev1.Probe{
									ProbeHandler:  corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: dependency.healthPath, Port: intstr.FromInt(dependency.healthPort)}},
									PeriodSeconds: 1, TimeoutSeconds: 1,
								},
							}},
							Volumes: []corev1.Volume{{Name: "data", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}},
						},
					},
				},
			}
			require.NoError(t, env.Client().Create(ctx, dependencyDeployment))

			t.Log("Wait for the dependency Pod to become ready before starting the frontend and worker")
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				deployment := &appsv1.Deployment{}
				require.NoError(c, env.Client().Get(ctx, client.ObjectKeyFromObject(dependencyDeployment), deployment))
				require.Equal(c, int32(1), deployment.Status.AvailableReplicas)
			}, 2*time.Minute, time.Second)

			t.Log("Create a frontend with explicit startup protection and a runtime 1.6.0 mock worker")
			const dependencyEndpointGate = "dynamo.nvidia.com/wait-for-dependency-endpoint"
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				ObjectMeta: metav1.ObjectMeta{
					Name: "late-" + dependency.name, Namespace: env.Namespace(),
					Annotations: map[string]string{commonconsts.KubeAnnotationEnableGrove: "false"},
				},
			}
			for _, componentType := range []nvidiacomv1beta1.ComponentType{nvidiacomv1beta1.ComponentTypeFrontend, nvidiacomv1beta1.ComponentTypeWorker} {
				component := nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
					ComponentName: string(componentType), ComponentType: componentType,
					RuntimeVersionOverride: "1.6.0", Replicas: ptr.To(int32(1)),
					SharedMemorySize: ptr.To(resource.MustParse("0")),
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
						TerminationGracePeriodSeconds: ptr.To(int64(5)),
						Containers: []corev1.Container{{
							Name: commonconsts.MainContainerName, Image: image, ImagePullPolicy: corev1.PullIfNotPresent,
							Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{
								corev1.ResourceCPU: resource.MustParse("200m"), corev1.ResourceMemory: resource.MustParse("256Mi"),
							}},
							Env: []corev1.EnvVar{
								{Name: "HF_HUB_OFFLINE", Value: "1"},
								{Name: "DYN_SDK_DISABLE_ANSI_LOGGING", Value: "1"},
							},
							VolumeMounts: []corev1.VolumeMount{{Name: "model", MountPath: modelPath, ReadOnly: true}},
						}},
						Volumes: []corev1.Volume{{Name: "model", VolumeSource: corev1.VolumeSource{
							ConfigMap: &corev1.ConfigMapVolumeSource{LocalObjectReference: corev1.LocalObjectReference{Name: modelConfig.Name}},
						}}},
					}},
				}
				// Explicit protection also supports graphs whose origin predates the generated default.
				if componentType == nvidiacomv1beta1.ComponentTypeFrontend {
					component.PodTemplate.Spec.Containers[0].Env = append(component.PodTemplate.Spec.Containers[0].Env,
						corev1.EnvVar{Name: "DYN_HTTP_PORT", Value: fmt.Sprint(frontendHTTPPort)})
					component.PodTemplate.Spec.Containers[0].Ports = []corev1.ContainerPort{{Name: "http", ContainerPort: int32(frontendHTTPPort)}}
					component.PodTemplate.Spec.Containers[0].StartupProbe = &corev1.Probe{
						ProbeHandler:  corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: "/live", Port: intstr.FromString("http")}},
						PeriodSeconds: 10, TimeoutSeconds: 1, FailureThreshold: 30,
					}
				}
				if componentType == nvidiacomv1beta1.ComponentTypeWorker {
					// Delay the worker so the frontend exercises the etcd outage with its startup probe.
					if dependency.name == "etcd" {
						component.PodTemplate.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: dependencyEndpointGate}}
					}
					component.PodTemplate.Spec.Containers[0].Command = []string{"python3"}
					component.PodTemplate.Spec.Containers[0].Args = []string{"-m", "dynamo.mocker", "--model-path", modelPath, "--model-name", "mock-llama"}
				}
				// The runtime connects to NATS only for a plane that uses it, not for NATS_SERVER alone.
				if dependency.name == "nats" {
					component.PodTemplate.Spec.Containers[0].Env = append(component.PodTemplate.Spec.Containers[0].Env,
						corev1.EnvVar{Name: "DYN_EVENT_PLANE", Value: "nats"})
				}
				dgd.Spec.Components = append(dgd.Spec.Components, component)
			}
			require.NoError(t, env.Client().Create(ctx, dgd))

			t.Log("Start the production DGD and DCD controllers with the selected dependency")
			dependencyHost := fmt.Sprintf("%s.%s.svc.cluster.local", dependency.name, env.Namespace())
			operatorConfig := clusterTestRestrictedConfig(env.Namespace())
			if dependency.name == "nats" {
				operatorConfig.Infrastructure.NATSAddress = fmt.Sprintf("nats://%s:%d", dependencyHost, dependency.port)
			} else {
				operatorConfig.Infrastructure.NATSAddress = ""
				operatorConfig.Discovery.Backend = configv1alpha1.DiscoveryBackendEtcd
				operatorConfig.Infrastructure.ETCDAddress = fmt.Sprintf("http://%s:%d", dependencyHost, dependency.port)
			}
			env.StartManager(func(mgr ctrl.Manager) error {
				setupOptions := SetupOptions{Config: operatorConfig, RuntimeConfig: &commoncontroller.RuntimeConfig{}}
				if err := SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{SetupOptions: setupOptions}); err != nil {
					return err
				}
				return SetupDynamoComponentDeployment(mgr, DynamoComponentDeploymentSetupOptions{SetupOptions: setupOptions})
			})

			t.Log("Wait for the first main container to run and record every application Pod observed")
			podSelector := client.MatchingLabels{commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name}
			podIDs := make(map[string]types.UID)
			var earliestStart time.Time
			var firstPod string
			var firstComponent string
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				pods := &corev1.PodList{}
				require.NoError(c, env.Client().List(ctx, pods, client.InNamespace(env.Namespace()), podSelector))
				require.LessOrEqual(c, len(pods.Items), 2)

				earliestStart = time.Time{}
				firstPod = ""
				firstComponent = ""
				for _, pod := range pods.Items {
					recordDependencyStartupPod(c, &pod, podIDs)
					if len(pod.Status.ContainerStatuses) == 0 {
						continue
					}
					require.Len(c, pod.Status.ContainerStatuses, 1)
					status := pod.Status.ContainerStatuses[0]
					require.Equal(c, commonconsts.MainContainerName, status.Name)
					require.Zero(c, status.RestartCount)
					if status.State.Running != nil && (firstPod == "" || status.State.Running.StartedAt.Time.Before(earliestStart)) {
						earliestStart = status.State.Running.StartedAt.Time
						firstPod = pod.Name
						firstComponent = pod.Labels[commonconsts.KubeLabelDynamoComponentType]
					}
				}
				require.NotEmpty(c, firstPod)
			}, 2*time.Minute, time.Second)

			if dependency.name == "etcd" {
				require.Equal(t, string(nvidiacomv1beta1.ComponentTypeFrontend), firstComponent, "the frontend must drive etcd recovery")
			}

			t.Log("Keep the dependency unavailable for 60 seconds from the first container start and observe its retry")
			const (
				startupConnectTimeout = 2 * time.Minute
				maxRetryBackoff       = 30 * time.Second // etcd's startup retry cap
				connectionMargin      = 5 * time.Second
				endpointReadyTimeout  = 10 * time.Second
			)
			endpointReadyBy := earliestStart.Add(startupConnectTimeout - maxRetryBackoff - connectionMargin)
			restoreBy := endpointReadyBy.Add(-endpointReadyTimeout)
			outageUntil := earliestStart.Add(time.Minute)
			restoreCtx, cancelRestore := context.WithDeadline(ctx, restoreBy)
			defer cancelRestore()
			ticker := time.NewTicker(2 * time.Second)
			defer ticker.Stop()
			for {
				pods := &corev1.PodList{}
				require.NoError(t, env.Client().List(restoreCtx, pods, client.InNamespace(env.Namespace()), podSelector),
					"observe the application Pods before restoring %s", dependency.name)
				require.LessOrEqual(t, len(pods.Items), 2)
				firstPodRunning := false
				for _, pod := range pods.Items {
					recordDependencyStartupPod(t, &pod, podIDs)
					for _, condition := range pod.Status.Conditions {
						if condition.Type == corev1.PodReady {
							require.NotEqual(t, corev1.ConditionTrue, condition.Status)
						}
					}
					if len(pod.Status.ContainerStatuses) == 0 {
						continue
					}
					require.Len(t, pod.Status.ContainerStatuses, 1)
					status := pod.Status.ContainerStatuses[0]
					require.Equal(t, commonconsts.MainContainerName, status.Name)
					require.Nil(t, status.State.Terminated)
					require.Nil(t, status.LastTerminationState.Terminated)
					require.Zero(t, status.RestartCount)
					require.False(t, status.Ready)
					if pod.Name == firstPod {
						firstPodRunning = status.State.Running != nil
					}
				}
				require.True(t, firstPodRunning, "first application Pod %s stopped running during the outage", firstPod)

				// Restore the dependency once the first container has retried, even if its peer is pending.
				if !time.Now().Before(outageUntil) {
					logs, err := kubeClient.CoreV1().Pods(env.Namespace()).GetLogs(firstPod, &corev1.PodLogOptions{
						Container: commonconsts.MainContainerName,
					}).Timeout(2 * time.Second).DoRaw(restoreCtx)
					if err == nil && strings.Contains(string(logs), dependency.retryLog) {
						break
					}
				}
				select {
				case <-restoreCtx.Done():
					t.Fatalf("wait for Pod %s to retry before restoring %s: %v", firstPod, dependency.name, restoreCtx.Err())
				case <-ticker.C:
				}
			}

			t.Log("Expose the ready dependency Pod and wait for its Service endpoint before the last retry window")
			serviceBeforeRestore := dependencyService.DeepCopy()
			dependencyService.Spec.Selector = dependencyLabels
			require.NoError(t, env.Client().Patch(restoreCtx, dependencyService, client.MergeFrom(serviceBeforeRestore)),
				"restore %s before its endpoint publication window", dependency.name)
			cancelRestore()

			endpointCtx, cancelEndpoint := context.WithDeadline(ctx, endpointReadyBy)
			defer cancelEndpoint()
			require.Eventually(t, func() bool {
				slices := &discoveryv1.EndpointSliceList{}
				if err := env.Client().List(endpointCtx, slices, client.InNamespace(env.Namespace()), client.MatchingLabels{discoveryv1.LabelServiceName: dependency.name}); err != nil {
					return false
				}
				for _, slice := range slices.Items {
					for _, endpoint := range slice.Endpoints {
						if ptr.Deref(endpoint.Conditions.Ready, false) {
							return true
						}
					}
				}
				return false
			}, time.Until(endpointReadyBy), time.Second, "publish the %s endpoint with time left for a startup retry", dependency.name)

			if dependency.name == "etcd" {
				t.Log("Release the pending worker only after the etcd endpoint is ready")
				var worker corev1.Pod
				require.EventuallyWithT(t, func(c *assert.CollectT) {
					pods := &corev1.PodList{}
					require.NoError(c, env.Client().List(ctx, pods, client.InNamespace(env.Namespace()), client.MatchingLabels{
						commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
						commonconsts.KubeLabelDynamoComponentType:       string(nvidiacomv1beta1.ComponentTypeWorker),
					}))
					require.Len(c, pods.Items, 1)
					worker = pods.Items[0]
					recordDependencyStartupPod(c, &worker, podIDs)
				}, 2*time.Minute, time.Second)
				require.Equal(t, []corev1.PodSchedulingGate{{Name: dependencyEndpointGate}}, worker.Spec.SchedulingGates)
				require.Empty(t, worker.Spec.NodeName)
				beforeRelease := worker.DeepCopy()
				worker.Spec.SchedulingGates = nil
				require.NoError(t, env.Client().Patch(ctx, &worker, client.MergeFrom(beforeRelease)))
			}

			t.Log("Wait for both application Pods to become ready with no restarts")
			var frontendPod string
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				pods := &corev1.PodList{}
				require.NoError(c, env.Client().List(ctx, pods, client.InNamespace(env.Namespace()), podSelector))
				require.Len(c, pods.Items, 2)
				frontendPod = ""
				for _, pod := range pods.Items {
					recordDependencyStartupPod(c, &pod, podIDs)
					require.Len(c, pod.Status.ContainerStatuses, 1)
					status := pod.Status.ContainerStatuses[0]
					require.Equal(c, commonconsts.MainContainerName, status.Name)
					require.Zero(c, status.RestartCount)
					require.Nil(c, status.LastTerminationState.Terminated)
					require.True(c, status.Ready)
					if pod.Labels[commonconsts.KubeLabelDynamoComponentType] == string(nvidiacomv1beta1.ComponentTypeFrontend) {
						frontendPod = pod.Name
					}
				}
				require.NotEmpty(c, frontendPod)
				require.Len(c, podIDs, 2)
			}, 2*time.Minute, time.Second)

			t.Log("Verify worker discovery through the frontend models API using the Kubernetes pod proxy")
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				body, err := kubeClient.CoreV1().RESTClient().Get().Namespace(env.Namespace()).Resource("pods").
					Name(fmt.Sprintf("%s:%d", frontendPod, frontendHTTPPort)).SubResource("proxy").Suffix("v1/models").Timeout(5 * time.Second).DoRaw(ctx)
				require.NoError(c, err)
				var models struct {
					Data []struct {
						ID string `json:"id"`
					} `json:"data"`
				}
				require.NoError(c, json.Unmarshal(body, &models))
				var modelNames []string
				for _, model := range models.Data {
					modelNames = append(modelNames, model.ID)
				}
				require.Contains(c, modelNames, "mock-llama")
			}, time.Minute, time.Second)

			t.Log("Create the guide's LoadBalancer Service and reach the frontend through its named HTTP port")
			guide, err := os.ReadFile("../../../../docs/fern/pages/kubernetes/model-deployment/expose-the-frontend.md")
			require.NoError(t, err)
			_, option, found := strings.Cut(string(guide), "## Option 2: A LoadBalancer Service")
			require.True(t, found)
			_, block, found := strings.Cut(option, "```bash\n")
			require.True(t, found)
			command, _, found := strings.Cut(block, "\n```")
			require.True(t, found)
			command, _, found = strings.Cut(command, " > ")
			require.True(t, found)
			command = strings.NewReplacer("\\\n", "", "<name>", dgd.Name, "<namespace>", env.Namespace()).Replace(command)
			args := strings.Fields(command)
			require.NotEmpty(t, args)
			require.Equal(t, "kubectl", args[0])
			args = append([]string{"--context", clusterenv.RequireEnv(t, clusterenv.ContextEnvVar)}, args[1:]...)
			commandCtx, cancelCommand := context.WithTimeout(ctx, 30*time.Second)
			defer cancelCommand()
			manifest, err := exec.CommandContext(commandCtx, "../../bin/kubectl", args...).Output()
			require.NoError(t, err)
			var loadBalancer corev1.Service
			require.NoError(t, yaml.Unmarshal(manifest, &loadBalancer))
			require.Equal(t, corev1.ServiceTypeLoadBalancer, loadBalancer.Spec.Type)
			require.Len(t, loadBalancer.Spec.Ports, 1)
			require.Equal(t, int32(8000), loadBalancer.Spec.Ports[0].Port)
			require.Equal(t, intstr.FromString("http"), loadBalancer.Spec.Ports[0].TargetPort)
			require.NoError(t, env.Client().Create(ctx, &loadBalancer))
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				endpoints := &discoveryv1.EndpointSliceList{}
				require.NoError(c, env.Client().List(ctx, endpoints, client.InNamespace(env.Namespace()),
					client.MatchingLabels{discoveryv1.LabelServiceName: loadBalancer.Name}))
				require.NotEmpty(c, endpoints.Items)
				for _, slice := range endpoints.Items {
					require.Len(c, slice.Ports, 1)
					require.Equal(c, int32(frontendHTTPPort), ptr.Deref(slice.Ports[0].Port, 0))
				}
				_, err := kubeClient.CoreV1().RESTClient().Get().Namespace(env.Namespace()).Resource("services").
					Name(loadBalancer.Name + ":8000").SubResource("proxy").Suffix("live").Timeout(5 * time.Second).DoRaw(ctx)
				require.NoError(c, err)
			}, time.Minute, time.Second)

			t.Log("Verify that the first application Pod retried the dependency connection before recovering")
			logs, err := kubeClient.CoreV1().Pods(env.Namespace()).GetLogs(firstPod, &corev1.PodLogOptions{Container: commonconsts.MainContainerName}).DoRaw(ctx)
			require.NoError(t, err)
			require.Contains(t, string(logs), dependency.retryLog)
			if dependency.name == "nats" {
				for _, field := range []string{"attempt=", "error_kind=", "remaining=", "retry_in=", "NATS startup connection established after retry"} {
					require.Contains(t, string(logs), field)
				}
				require.NotContains(t, string(logs), dependencyHost)
			}
		})
	}
}

func recordDependencyStartupPod(t require.TestingT, pod *corev1.Pod, podIDs map[string]types.UID) {
	component := pod.Labels[commonconsts.KubeLabelDynamoComponentType]
	require.Contains(t, []nvidiacomv1beta1.ComponentType{nvidiacomv1beta1.ComponentTypeFrontend, nvidiacomv1beta1.ComponentTypeWorker},
		nvidiacomv1beta1.ComponentType(component))
	if uid, seen := podIDs[component]; seen {
		require.Equal(t, uid, pod.UID, "%s Pod was replaced", component)
		return
	}
	podIDs[component] = pod.UID
}
