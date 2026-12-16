// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"math/big"
	"path"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	consts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	componentdeployment "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/component"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	lpx "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/secret"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

const (
	deploymentUIDLabel = "lpx.nvidia.com/deployment-uid"
	// clientCertAnnotation publishes an agent Pod's client certificate, base64 DER.
	clientCertAnnotation = "lpx.nvidia.com/client-cert"
	// clientIdentityAnnotation names the identity Secret and its certificate's SHA-256 on every
	// clique and scaling group. New keys change it, so Grove rolls every Pod onto them.
	clientIdentityAnnotation = "lpx.nvidia.com/client-identity"
	// identityVolume and identityMountPath belong to the operator in agent templates.
	identityVolume    = "lpx-identity"
	identityMountPath = "/etc/lpx/identity"
)

// resolveWorkloads resolves and names each workload using the selected checkpoint policy.
// deployment and dgd must be non-nil; dgd must have passed admission.
// Inputs are not mutated.
func (r *graphReconciler) resolveWorkloads(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
) ([]*lpx.Workload, error) {
	registry := r.modelRegistry
	if !adoptBuildCheckpoints(r.config.Infrastructure.ModelExpressURL, deployment) {
		registry = lpx.WithoutBuildCheckpoints(registry)
	}
	return lpx.ResolveWorkloads(ctx, r.Client, dgd, dynamo.PCSNameForLPX(deployment), registry)
}

// renderPodCliqueSet composes resolved workloads into one Grove envelope with
// serving Services for Kubernetes discovery.
// Inputs must be non-nil except existingPCS, which is nil during creation.
// Workloads must contain every component group.
// Inputs remain read-only.
func (r *graphReconciler) renderPodCliqueSet(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
	workloads []*lpx.Workload,
	existingPCS *grovev1alpha1.PodCliqueSet,
) (*grovev1alpha1.PodCliqueSet, []client.Object, error) {
	// Shared defaults and queue resolution belong to the single PCS envelope.
	pcs, err := dynamo.RenderLPXPodCliqueSet(ctx, dgd, r.config, r.runtimeConfig, dynamo.PCSNameForLPX(deployment), existingPCS)
	if err != nil {
		return nil, nil, err
	}

	var resources []client.Object

	for _, workload := range workloads {
		// Render this workload's roles using the full graph for shared defaults.
		rendered, err := dynamo.RenderLPXWorkloadTemplates(dgd, r.config, r.runtimeConfig, r.dockerSecretRetriever, workload)
		if err != nil {
			return nil, nil, err
		}

		// Discovery selects only this workload's serving role; all auxiliary roles stay private.
		// A workload whose component serves no Dynamo endpoint has no serving role.
		component := dgd.GetComponentByName(workload.ServingComponentName())
		serves := lpx.ServesEndpoint(component)
		serving := workload.ServingTemplate()

		placed, err := cyborgPlacementApplies(component, workload)
		if err != nil {
			return nil, nil, err
		}
		if placed && r.config.Namespace.Restricted != "" {
			return nil, nil, fmt.Errorf("component %q: annotation %s needs cluster-wide Node access, which namespace-restricted mode does not have",
				component.ComponentName, cyborgPlacementAnnotation)
		}

		// Grove refuses replica changes during a Coherent update, but each replaced
		// replica starts with the template count and needs a Cyborg Pod in every fabric pod.
		if placed && dynamo.GroveCoherentUpdateSelected(pcs) {
			return nil, nil, fmt.Errorf("component %q: annotation %s is not supported with the Coherent update strategy, which defers the Cyborg capacity that a replaced replica needs",
				component.ComponentName, cyborgPlacementAnnotation)
		}

		for _, clique := range rendered.Cliques {
			if token := deployment.Annotations[dynamo.LPXRestartAnnotation]; token != "" {
				clique.Annotations[consts.RestartAnnotation] = token
			}
			// Only this controller sets the placement label, the placement gate and the
			// labels of a pin. An authored label would make a new Pod look placed, and no
			// controller removes an authored gate. Kubernetes accepts a gate only at Pod
			// creation, so the gate of a placed Cyborg is in its template.
			for _, label := range []string{cyborgPlacementLabel, cyborgFabricPodLabel, cyborgFabricPodRankLabel, cyborgReplicaIndexLabel} {
				delete(clique.Labels, label)
			}
			clique.Spec.PodSpec.SchedulingGates = slices.DeleteFunc(slices.Clone(clique.Spec.PodSpec.SchedulingGates), func(gate corev1.PodSchedulingGate) bool {
				return gate.Name == cyborgPlacementGate
			})
			if placed && clique.Name == workload.ConductorTemplate() {
				clique.Labels[cyborgPlacementLabel] = cyborgPlacementPerFabricPod
				clique.Spec.PodSpec.SchedulingGates = append(clique.Spec.PodSpec.SchedulingGates, corev1.PodSchedulingGate{Name: cyborgPlacementGate})
				// The same holds for the pipeline shape: Grove copies an authored stage to
				// each Pod, and the placement would read that Pod as one with a stage.
				for _, annotation := range []string{cyborgPipelineStageAnnotation, cyborgPipelineStageCountAnnotation, cyborgPipelineStagesAnnotation} {
					delete(clique.Annotations, annotation)
				}
				// A placed workload has one model, thus one plan and one layout.
				cyborgPartitions := workload.ModelProjections()[0].CyborgPartitions()
				layout := make([]string, 0, len(cyborgPartitions))
				for _, partitions := range cyborgPartitions {
					layout = append(layout, strconv.Itoa(partitions))
				}
				clique.Annotations[cyborgPartitionsAnnotation] = strings.Join(layout, ",")
			} else {
				// An authored layout on a PodClique without a placement is not a layout of
				// this controller.
				delete(clique.Annotations, cyborgPartitionsAnnotation)
			}
			delete(clique.Labels, dynamo.LPXServingLabel)
			if serves && clique.Name == serving {
				clique.Labels[dynamo.LPXServingLabel] = consts.KubeLabelValueTrue
			} else {
				delete(clique.Labels, consts.KubeLabelDynamoDiscoveryEnabled)
				delete(clique.Labels, consts.KubeLabelDynamoDiscoveryBackend)
				delete(clique.Labels, consts.KubeLabelDynamoBaseModelHash)
			}
		}

		// Keep workload templates in canonical component order.
		pcs.Spec.Template.Cliques = append(pcs.Spec.Template.Cliques, rendered.Cliques...)
		pcs.Spec.Template.PodCliqueScalingGroupConfigs = append(pcs.Spec.Template.PodCliqueScalingGroupConfigs, rendered.ScalingGroup)

		// Kubernetes discovery exposes only this workload's serving role within its PCS.
		if serves && commoncontroller.IsK8sDiscoveryEnabled(r.config.Discovery.Backend, dgd.Annotations) {
			service, err := componentdeployment.RenderService(componentdeployment.ServiceParams{
				ServiceName: workload.ResourcePrefix() + "-serve", Namespace: deployment.Namespace,
				ComponentType: string(component.ComponentType), ComponentName: component.ComponentName,
				DynamoNamespace: dgd.GetDynamoNamespaceForComponent(component), IsK8sDiscovery: true,
				Labels:      dynamo.GetDGDComponentResourceLabels(dgd, component.ComponentName, component),
				Annotations: dynamo.GetDGDComponentResourceAnnotations(dgd, component.ComponentName, component),
			})
			if err != nil {
				return nil, nil, err
			}
			service.Spec.Selector[dynamo.LPXServingLabel] = consts.KubeLabelValueTrue
			service.Spec.Selector[grovecommon.LabelPartOfKey] = pcs.Name
			// Only rank 0 of an Agent serves; other ranks stand by and answer 404. A hybrid
			// workload serves through its Cyborg Pods, every one of which serves.
			if workload.Pipeline() != lpx.PipelineHybrid {
				service.Spec.Selector[grovecommon.LabelPodCliquePodIndex] = "0"
			}
			for _, clique := range rendered.Cliques {
				if clique.Name != serving {
					continue
				}
				if port, ok := hostNetworkSystemPort(&clique.Spec.PodSpec); ok {
					for i := range service.Spec.Ports {
						if service.Spec.Ports[i].Name == consts.DynamoSystemPortName {
							service.Spec.Ports[i].TargetPort = intstr.FromInt32(port)
						}
					}
				}
			}
			resources = append(resources, service)
		}

	}

	stampDeploymentIdentity(deployment, pcs, resources)

	// Enforce the aggregate size budget after identity and discovery metadata are final;
	// stampClientIdentity checks it again after adding the client identity.
	if err := checkPodCliqueSetSize(pcs); err != nil {
		return nil, nil, err
	}
	return pcs, resources, nil
}

// hostNetworkSystemPort returns the fixed DYN_SYSTEM_PORT of a host-network runtime container
// that declares no system port, which a Service then cannot target by name.
func hostNetworkSystemPort(podSpec *corev1.PodSpec) (int32, bool) {
	if !podSpec.HostNetwork {
		return 0, false
	}
	runtime := common.FindContainerByName(podSpec.InitContainers, consts.RuntimeContainerName)
	if runtime == nil || slices.ContainsFunc(runtime.Ports, func(port corev1.ContainerPort) bool {
		return port.Name == consts.DynamoSystemPortName
	}) {
		return 0, false
	}
	// The last entry of a repeated variable wins in the container.
	var env *corev1.EnvVar
	for i := range runtime.Env {
		if runtime.Env[i].Name == "DYN_SYSTEM_PORT" {
			env = &runtime.Env[i]
		}
	}
	if env == nil || env.ValueFrom != nil {
		return 0, false
	}
	port, err := strconv.Atoi(strings.TrimSpace(env.Value))
	if err != nil || port < 1 || port > 65535 {
		return 0, false
	}
	return int32(port), true
}

// ServingPodSystemPort returns the port of a serving LPX Pod. pod must be non-nil.
// Agent Pods serve only at index zero; every serving Cyborg Pod is retained.
func ServingPodSystemPort(pod *corev1.Pod) (int32, bool) {
	if pod.Labels[dynamo.LPXServingLabel] != consts.KubeLabelValueTrue {
		return 0, false
	}

	// Apply the same rank selection as the workload's serving Service.
	switch pod.Annotations[lpxv1alpha1.PodRoleAnnotation] {
	case lpxv1alpha1.PodRoleAgent:
		if pod.Labels[grovecommon.LabelPodCliquePodIndex] != "0" {
			return 0, false
		}
	case lpxv1alpha1.PodRoleConductor, lpxv1alpha1.PodRoleCyborgWorker:
	default:
		return 0, false
	}

	// A named target resolves against each live Pod, including during a rollout.
	runtime := common.FindContainerByName(pod.Spec.InitContainers, consts.RuntimeContainerName)
	if runtime != nil {
		for _, port := range runtime.Ports {
			if port.Name == consts.DynamoSystemPortName {
				return port.ContainerPort, true
			}
		}
	}
	if port, ok := hostNetworkSystemPort(&pod.Spec); ok {
		return port, true
	}
	return consts.DynamoSystemPort, true
}

func checkPodCliqueSetSize(pcs *grovev1alpha1.PodCliqueSet) error {
	serialized, err := json.Marshal(pcs)
	if err != nil {
		return fmt.Errorf("serializing selected LPX PodCliqueSet: %w", err)
	}
	if len(serialized) > lpx.MaxRenderedPodCliqueSetBytes {
		return fmt.Errorf("rendered LPX PodCliqueSet is %d bytes; maximum is %d", len(serialized), lpx.MaxRenderedPodCliqueSetBytes)
	}
	return nil
}

// stampDeploymentIdentity propagates stable ownership labels and annotations, never DGD revision.
func stampDeploymentIdentity(deployment *v1alpha1.LPXGraphDeployment, pcs *grovev1alpha1.PodCliqueSet, resources []client.Object) {
	stamp := func(annotations *map[string]string) {
		if *annotations == nil {
			*annotations = make(map[string]string)
		}
		(*annotations)[lpx.DeploymentNameAnnotation] = deployment.Name
	}
	stampOwnerLabel := func(object client.Object) {
		labels := object.GetLabels()
		if labels == nil {
			labels = make(map[string]string)
		}
		labels[deploymentUIDLabel] = string(deployment.UID)
		object.SetLabels(labels)
	}
	stamp(&pcs.Annotations)
	stampOwnerLabel(pcs)
	for _, clique := range pcs.Spec.Template.Cliques {
		stamp(&clique.Annotations)
	}
	for i := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
		stamp(&pcs.Spec.Template.PodCliqueScalingGroupConfigs[i].Annotations)
	}
	for _, resource := range resources {
		annotations := resource.GetAnnotations()
		stamp(&annotations)
		resource.SetAnnotations(annotations)
		stampOwnerLabel(resource)
	}
}

// renderDesiredPodCliqueSet renders the PCS and stamps the DGD's client identity on it.
func (r *graphReconciler) renderDesiredPodCliqueSet(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
	workloads []*lpx.Workload,
	existingPCS *grovev1alpha1.PodCliqueSet,
) (*grovev1alpha1.PodCliqueSet, []client.Object, error) {
	pcs, resources, err := r.renderPodCliqueSet(ctx, deployment, dgd, workloads, existingPCS)
	if err != nil {
		return nil, nil, err
	}
	return pcs, resources, r.stampClientIdentity(ctx, dgd, pcs)
}

// stampClientIdentity gives every LPX Pod its DGD's UID label, and mounts into each agent Pod's main
// container the DGD's client key and certificate from Secret lpx-id-<DGD UID> plus the optional
// lpx-server-ca bundle. The Secret is created once, never rewritten and never adopted. Agent Pods
// also publish the certificate in an annotation, so node-side software can authenticate them.
// Secret references to the cluster-wide MPI SSH Secret in LPX Pods get the DGD's own SSH key pair
// instead, under the same key names, so one DGD's key no longer opens another DGD's Pods.
func (r *graphReconciler) stampClientIdentity(ctx context.Context, dgd *v1beta1.DynamoGraphDeployment, pcs *grovev1alpha1.PodCliqueSet) error {
	name := "lpx-id-" + string(dgd.UID)
	key := client.ObjectKey{Namespace: dgd.Namespace, Name: name}
	identity := &corev1.Secret{}
	err := r.Get(ctx, key, identity)
	if apierrors.IsNotFound(err) {
		if identity, err = newClientIdentitySecret(dgd.Namespace, name); err == nil {
			if err = controllerutil.SetControllerReference(dgd, identity, r.Scheme()); err == nil {
				// An earlier reconcile may have created it before the cache observed it.
				if err = r.Create(ctx, identity); apierrors.IsAlreadyExists(err) {
					// Decode into a fresh object, so nothing generated above survives into the ownership check.
					identity = &corev1.Secret{}
					err = r.apiReader.Get(ctx, key, identity)
				}
			}
		}
	}
	if err != nil {
		return fmt.Errorf("LPX client identity Secret %s/%s: %w", dgd.Namespace, name, err)
	}
	block, _ := pem.Decode(identity.Data["client.pem"])
	if !metav1.IsControlledBy(identity, dgd) || block == nil {
		return fmt.Errorf("LPX client identity Secret %s/%s is not controlled by this DGD or holds no certificate", dgd.Namespace, name)
	}

	// Template items keep resolving; without items, only the SSH keys are projected.
	sshItems := func(items []corev1.KeyToPath) []corev1.KeyToPath {
		if len(items) > 0 {
			return items
		}
		return []corev1.KeyToPath{{Key: "private.key", Path: "private.key"}, {Key: "private.key.pub", Path: "private.key.pub"}}
	}
	// A recreated Secret holds new keys under the same name, so the marker names the certificate too.
	marker := fmt.Sprintf("%s/%x", name, sha256.Sum256(block.Bytes))
	for i := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
		group := &pcs.Spec.Template.PodCliqueScalingGroupConfigs[i]
		if group.Annotations == nil {
			group.Annotations = make(map[string]string)
		}
		group.Annotations[clientIdentityAnnotation] = marker
	}
	for _, clique := range pcs.Spec.Template.Cliques {
		if clique.Labels == nil {
			clique.Labels = make(map[string]string)
		}
		clique.Labels[consts.KubeLabelDynamoGraphDeploymentUID] = string(dgd.UID)
		if clique.Annotations == nil {
			clique.Annotations = make(map[string]string)
		}
		clique.Annotations[clientIdentityAnnotation] = marker
		for i := range clique.Spec.PodSpec.Volumes {
			volume := &clique.Spec.PodSpec.Volumes[i]
			if volume.Secret != nil && volume.Secret.SecretName == r.config.MPI.SSHSecretName {
				volume.Secret.SecretName, volume.Secret.Items = name, sshItems(volume.Secret.Items)
			}
			for _, source := range ptr.Deref(volume.Projected, corev1.ProjectedVolumeSource{}).Sources {
				if source.Secret != nil && source.Secret.Name == r.config.MPI.SSHSecretName {
					source.Secret.Name, source.Secret.Items = name, sshItems(source.Secret.Items)
				}
			}
		}
		if clique.Annotations[lpxv1alpha1.PodRoleAnnotation] != lpxv1alpha1.PodRoleAgent {
			// Only agents publish a certificate; one authored on any other role is dropped.
			delete(clique.Annotations, clientCertAnnotation)
			continue
		}
		clique.Annotations[clientCertAnnotation] = base64.StdEncoding.EncodeToString(block.Bytes)
		spec := &clique.Spec.PodSpec
		if slices.ContainsFunc(spec.Volumes, func(v corev1.Volume) bool { return v.Name == identityVolume }) {
			return fmt.Errorf("LPX agent template %s already defines volume %q, which the operator adds", clique.Name, identityVolume)
		}
		spec.Volumes = append(spec.Volumes, corev1.Volume{Name: identityVolume,
			Projected: &corev1.ProjectedVolumeSource{DefaultMode: new(int32(0o440)), Sources: []corev1.VolumeProjection{
				{Secret: &corev1.SecretProjection{
					Name:  name,
					Items: []corev1.KeyToPath{{Key: "client.pem", Path: "client.pem"}, {Key: "client.key", Path: "client.key"}},
				}},
				// Optional, so Pods start where the platform has not published it.
				{Secret: &corev1.SecretProjection{
					Name:     "lpx-server-ca",
					Items:    []corev1.KeyToPath{{Key: "ca.crt", Path: "ca.pem"}},
					Optional: new(true),
				}},
			}}})
		// Only the agent's main runtime authenticates to LPUD; a missing main must fail, never mount nowhere.
		container := common.FindContainerByName(spec.Containers, consts.MainContainerName)
		if container == nil {
			return fmt.Errorf("LPX agent template %s has no %q container", clique.Name, consts.MainContainerName)
		}
		if slices.ContainsFunc(container.VolumeMounts, func(m corev1.VolumeMount) bool { return path.Clean(m.MountPath) == identityMountPath }) {
			return fmt.Errorf("LPX agent template %s already mounts %s, which the operator owns", clique.Name, identityMountPath)
		}
		container.VolumeMounts = append(container.VolumeMounts,
			corev1.VolumeMount{Name: identityVolume, MountPath: identityMountPath, ReadOnly: true})
	}
	return checkPodCliqueSetSize(pcs)
}

// newClientIdentitySecret returns an Ed25519 key with its self-signed, non-CA client certificate,
// valid from one hour ago for ten years, and an SSH key pair.
func newClientIdentitySecret(namespace, name string) (*corev1.Secret, error) {
	now := time.Now()
	public, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return nil, err
	}
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 127))
	if err != nil {
		return nil, err
	}
	template := &x509.Certificate{
		SerialNumber:          serial,
		Subject:               pkix.Name{CommonName: name},
		NotBefore:             now.Add(-time.Hour),
		NotAfter:              now.AddDate(10, 0, 0),
		KeyUsage:              x509.KeyUsageDigitalSignature,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth},
		BasicConstraintsValid: true,
	}
	certDER, err := x509.CreateCertificate(rand.Reader, template, template, public, private)
	if err != nil {
		return nil, err
	}
	keyDER, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		return nil, err
	}
	sshKey, sshPub, err := secret.GenerateSSHKeyPair()
	if err != nil {
		return nil, err
	}
	return &corev1.Secret{
		Name: name, Namespace: namespace,
		Type: corev1.SecretTypeOpaque,
		// The key is never rewritten, so nobody may swap it in place either.
		Immutable: new(true),
		Data: map[string][]byte{
			"client.pem": pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: certDER}),
			"client.key": pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER}),
			// The shared MPI SSH Secret's key names, so template items resolve unchanged.
			"private.key":     sshKey,
			"private.key.pub": sshPub,
		},
	}, nil
}

// markBuildCheckpointAdoption records that new input adopts hybrid builds' own
// checkpoints. The record is the checkpointDownload status, which persists the
// decision while build downloads hold rendering across reconciles that each
// advance observedGeneration. Input counts as new until a reconcile
// acknowledges its generation, including input that an earlier operator never
// acknowledged: rendering that input changes the workload anyway, so adopting
// its checkpoint adds no extra roll. A deployment whose generation is
// acknowledged and that has no record keeps its workload across an
// operator-only upgrade. deployment is non-nil.
func markBuildCheckpointAdoption(modelExpressURL string, deployment *v1alpha1.LPXGraphDeployment) {
	if modelExpressURL == "" || deployment.Status.CheckpointDownload != nil ||
		deployment.Generation == deployment.Status.ObservedGeneration {
		return
	}
	deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{}
}

// adoptBuildCheckpoints reports whether hybrid builds' own checkpoints reach the
// Cyborg conductor: Model Express is configured and the deployment records
// adoption. Without Model Express the operator cannot confirm that a checkpoint
// is in model storage, so it projects none: removing the Model Express URL
// renders the authored conductor environment again, and restoring the URL
// resumes projection from the retained record after another download check.
// deployment is non-nil.
func adoptBuildCheckpoints(modelExpressURL string, deployment *v1alpha1.LPXGraphDeployment) bool {
	return modelExpressURL != "" && deployment.Status.CheckpointDownload != nil
}
