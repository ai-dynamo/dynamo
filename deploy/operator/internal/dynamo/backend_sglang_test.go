package dynamo

import (
	"errors"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
)

// Mock MultinodeDeployer for testing with no shell interpretation needed
type MockSimpleDeployer struct{}

func (m *MockSimpleDeployer) GetLeaderHostname(serviceName string) string {
	return "leader.example.com"
}

func (m *MockSimpleDeployer) GetHostNames(serviceName string, numberOfNodes int32) []string {
	hostnames := make([]string, numberOfNodes)
	hostnames[0] = m.GetLeaderHostname(serviceName)
	for i := int32(1); i < numberOfNodes; i++ {
		hostnames[i] = "worker" + string('0'+i) + ".example.com"
	}
	return hostnames
}

func (m *MockSimpleDeployer) GetNodeRank() (string, bool) {
	return "1", false // simple rank, no shell interpretation needed
}

func (m *MockSimpleDeployer) GetPodRank() string {
	return "1"
}

func (m *MockSimpleDeployer) NeedsDNSWait() bool {
	return false
}

// Mock MultinodeDeployer for testing with shell interpretation needed
type MockShellDeployer struct{}

func (m *MockShellDeployer) GetLeaderHostname(serviceName string) string {
	return "$(LEADER_HOST)"
}

func (m *MockShellDeployer) GetHostNames(serviceName string, numberOfNodes int32) []string {
	hostnames := make([]string, numberOfNodes)
	hostnames[0] = m.GetLeaderHostname(serviceName)
	for i := int32(1); i < numberOfNodes; i++ {
		hostnames[i] = "$(WORKER_" + string('0'+i) + "_HOST)"
	}
	return hostnames
}

func (m *MockShellDeployer) GetNodeRank() (string, bool) {
	return "$(WORKER_INDEX)", true // needs shell interpretation
}

func (m *MockShellDeployer) GetPodRank() string {
	return "$(WORKER_INDEX)"
}

func (m *MockShellDeployer) NeedsDNSWait() bool {
	return true
}

func TestSGLangBackend_RoleTemplateMultinodePreservesUserLaunchArguments(t *testing.T) {
	backend := &SGLangBackend{roleLaunchOwnership: roleLaunchOwnedByPodTemplate}
	container := &corev1.Container{
		Command:        []string{"python3"},
		Args:           []string{"-m", "dynamo.sglang", "--nnodes=2", "--node-rank=1", "--dist-init-addr=leader:29500"},
		LivenessProbe:  &corev1.Probe{},
		ReadinessProbe: &corev1.Probe{},
		StartupProbe:   &corev1.Probe{},
	}
	wantCommand := append([]string(nil), container.Command...)
	wantArgs := append([]string(nil), container.Args...)
	component := betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
		Multinode: &v1alpha1.MultinodeSpec{NodeCount: 2},
	})

	require.NoError(t, backend.UpdateContainer(container, 2, RoleWorker, component, "test-service", &GroveMultinodeDeployer{}, staticContainerGPUCount(0)))
	require.Equal(t, wantCommand, container.Command)
	require.Equal(t, wantArgs, container.Args)
	require.Nil(t, container.LivenessProbe)
	require.Nil(t, container.ReadinessProbe)
	require.Nil(t, container.StartupProbe)
}

func TestSGLangBackend_PythonCommandInjection(t *testing.T) {
	backend := &SGLangBackend{}

	tests := []struct {
		name              string
		numberOfNodes     int32
		role              Role
		multinodeDeployer MultinodeDeployer
		initialCommand    []string
		initialArgs       []string
		annotations       map[string]string
		expectedCommand   []string
		expectedArgs      []string
		description       string
	}{
		{
			name:              "single node python command no changes",
			numberOfNodes:     1,
			role:              RoleMain,
			multinodeDeployer: &MockSimpleDeployer{},
			initialCommand:    []string{"python3"},
			initialArgs:       []string{"-m", "dynamo.sglang"},
			expectedCommand:   []string{"python3"},
			expectedArgs:      []string{"-m", "dynamo.sglang"},
			description:       "Single node should not modify python commands",
		},
		{
			name:              "python command simple deployer - direct append",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockSimpleDeployer{},
			initialCommand:    []string{"python3"},
			initialArgs:       []string{"-m", "dynamo.sglang", "--model", "llama"},
			expectedCommand:   []string{"python3"},
			expectedArgs:      []string{"-m", "dynamo.sglang", "--model", "llama", "--dist-init-addr", "leader.example.com:29500", "--nnodes", "2", "--node-rank", "1"},
			description:       "Direct python command with simple deployer should append flags",
		},
		{
			// LWS worker returns $(LWS_WORKER_INDEX) with needsShell=false, so
			// flags are appended directly to Args and the kubelet expands both
			// $(LWS_LEADER_ADDRESS) and $(LWS_WORKER_INDEX) before the container
			// starts - no sh -c wrapper.
			name:              "python command LWS worker - direct append (kubelet expansion)",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &LWSMultinodeDeployer{},
			initialCommand:    []string{"python3"},
			initialArgs:       []string{"-m", "dynamo.sglang", "--model", "llama"},
			expectedCommand:   []string{"python3"},
			expectedArgs:      []string{"-m", "dynamo.sglang", "--model", "llama", "--dist-init-addr", "$(LWS_LEADER_ADDRESS):29500", "--nnodes", "2", "--node-rank", "$(LWS_WORKER_INDEX)"},
			description:       "LWS worker with direct python command should append flags without sh -c wrapping",
		},
		{
			// LWS leader uses rank 0 (plain integer literal) so needsShell is
			// false for both leader and worker roles.
			name:              "python command LWS leader - direct append",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &LWSMultinodeDeployer{},
			initialCommand:    []string{"python3"},
			initialArgs:       []string{"-m", "dynamo.sglang"},
			expectedCommand:   []string{"python3"},
			expectedArgs:      []string{"-m", "dynamo.sglang", "--dist-init-addr", "$(LWS_LEADER_ADDRESS):29500", "--nnodes", "2", "--node-rank", "0"},
			description:       "LWS leader with direct python command should append flags with kubelet-expanded leader hostname",
		},
		{
			name:              "new multinode leader uses topology aliases",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"python3"},
			initialArgs:       []string{"-m", "dynamo.sglang"},
			annotations: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0",
			},
			expectedCommand: []string{"python3"},
			expectedArgs: []string{
				"-m", "dynamo.sglang",
				"--dist-init-addr", commonconsts.DynamoLeaderAddressEnvVarReference + ":29500",
				"--nnodes", "2",
				"--node-rank", commonconsts.DynamoRankEnvVarReference,
			},
			description: "New leaders should use provider-independent topology aliases",
		},
		{
			name:              "new multinode worker uses topology aliases",
			numberOfNodes:     3,
			role:              RoleWorker,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"python3"},
			initialArgs:       []string{"-m", "dynamo.sglang"},
			annotations: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0",
			},
			expectedCommand: []string{"python3"},
			expectedArgs: []string{
				"-m", "dynamo.sglang",
				"--dist-init-addr", commonconsts.DynamoLeaderAddressEnvVarReference + ":29500",
				"--nnodes", "3",
				"--node-rank", commonconsts.DynamoRankEnvVarReference,
			},
			description: "New workers should use provider-independent topology aliases without a shell wrapper",
		},
		{
			name:              "python command shell deployer - shell wrapping",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockShellDeployer{},
			initialCommand:    []string{"python3"},
			initialArgs:       []string{"-m", "dynamo.sglang", "--model", "llama"},
			expectedCommand:   []string{"sh", "-c"},
			expectedArgs:      []string{"exec python3 -m dynamo.sglang --model llama --dist-init-addr $(LEADER_HOST):29500 --nnodes 2 --node-rank $(WORKER_INDEX)"},
			description:       "Direct python command with shell deployer should wrap with sh -c exec",
		},
		{
			name:              "python command leader role - always simple",
			numberOfNodes:     3,
			role:              RoleLeader,
			multinodeDeployer: &MockShellDeployer{},
			initialCommand:    []string{"python"},
			initialArgs:       []string{"-m", "dynamo.sglang"},
			expectedCommand:   []string{"python"},
			expectedArgs:      []string{"-m", "dynamo.sglang", "--dist-init-addr", "$(LEADER_HOST):29500", "--nnodes", "3", "--node-rank", "0"},
			description:       "Leader role should never use shell wrapping",
		},
		{
			name:              "python3.11 variant supported",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockSimpleDeployer{},
			initialCommand:    []string{"python3.11"},
			initialArgs:       []string{"-m", "dynamo.sglang"},
			expectedCommand:   []string{"python3.11"},
			expectedArgs:      []string{"-m", "dynamo.sglang", "--dist-init-addr", "leader.example.com:29500", "--nnodes", "2", "--node-rank", "1"},
			description:       "Python version variants should be recognized",
		},
		{
			name:              "absolute path python command supported",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockSimpleDeployer{},
			initialCommand:    []string{"/usr/bin/python3.8"},
			initialArgs:       []string{"-m", "dynamo.sglang", "--model", "llama"},
			expectedCommand:   []string{"/usr/bin/python3.8"},
			expectedArgs:      []string{"-m", "dynamo.sglang", "--model", "llama", "--dist-init-addr", "leader.example.com:29500", "--nnodes", "2", "--node-rank", "1"},
			description:       "Absolute path Python commands should be recognized",
		},
		{
			name:              "pyenv shims python command supported",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockShellDeployer{},
			initialCommand:    []string{"/home/user/.pyenv/shims/python3.9"},
			initialArgs:       []string{"-m", "dynamo.sglang"},
			expectedCommand:   []string{"sh", "-c"},
			expectedArgs:      []string{"exec /home/user/.pyenv/shims/python3.9 -m dynamo.sglang --dist-init-addr $(LEADER_HOST):29500 --nnodes 2 --node-rank $(WORKER_INDEX)"},
			description:       "Pyenv shims Python paths should be recognized and wrapped with shell",
		},
		{
			name:              "python command with module in command array - simple deployer",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockSimpleDeployer{},
			initialCommand:    []string{"python3", "-m", "dynamo.sglang"},
			initialArgs:       []string{"--model-path", "Qwen/Qwen3-0.6B", "--tp-size", "8"},
			expectedCommand:   []string{"python3", "-m", "dynamo.sglang"},
			expectedArgs:      []string{"--model-path", "Qwen/Qwen3-0.6B", "--tp-size", "8", "--dist-init-addr", "leader.example.com:29500", "--nnodes", "2", "--node-rank", "1"},
			description:       "Multi-element python command should have flags appended to args",
		},
		{
			name:              "python command with module in command array - shell deployer",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockShellDeployer{},
			initialCommand:    []string{"python3", "-m", "dynamo.sglang"},
			initialArgs:       []string{"--model-path", "Qwen/Qwen3-0.6B"},
			expectedCommand:   []string{"sh", "-c"},
			expectedArgs:      []string{"exec python3 -m dynamo.sglang --model-path Qwen/Qwen3-0.6B --dist-init-addr $(LEADER_HOST):29500 --nnodes 2 --node-rank $(WORKER_INDEX)"},
			description:       "Multi-element python command with shell deployer should wrap entire command",
		},
		{
			name:              "python command with no args - shell deployer",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockShellDeployer{},
			initialCommand:    []string{"python3", "-m", "dynamo.sglang"},
			initialArgs:       []string{},
			expectedCommand:   []string{"sh", "-c"},
			expectedArgs:      []string{"exec python3 -m dynamo.sglang --dist-init-addr $(LEADER_HOST):29500 --nnodes 2 --node-rank $(WORKER_INDEX)"},
			description:       "Multi-element python command with no args should still work with shell wrapper",
		},
		{
			name:              "non-python command multinode unchanged",
			numberOfNodes:     2,
			role:              RoleWorker,
			multinodeDeployer: &MockShellDeployer{},
			initialCommand:    []string{"java"},
			initialArgs:       []string{"-jar", "app.jar"},
			expectedCommand:   []string{"java"},
			expectedArgs:      []string{"-jar", "app.jar"}, // Args remain separate, no python found, no changes
			description:       "Non-python commands should remain unchanged (no flattening)",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			container := &corev1.Container{
				Command: append([]string{}, tt.initialCommand...),
				Args:    append([]string{}, tt.initialArgs...),
			}

			require.NoError(t, backend.UpdateContainer(container, tt.numberOfNodes, tt.role, betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: tt.annotations,
			}), "test-service", tt.multinodeDeployer, staticContainerGPUCount(0)))

			if !reflect.DeepEqual(container.Command, tt.expectedCommand) {
				t.Errorf("UpdateContainer() command = %v, want %v", container.Command, tt.expectedCommand)
			}

			if !reflect.DeepEqual(container.Args, tt.expectedArgs) {
				t.Errorf("UpdateContainer() args = %v, want %v", container.Args, tt.expectedArgs)
			}
		})
	}
}

func TestSGLangBackend_ShellCommandInjection(t *testing.T) {
	backend := &SGLangBackend{}

	tests := []struct {
		name              string
		numberOfNodes     int32
		role              Role
		multinodeDeployer MultinodeDeployer
		initialCommand    []string
		initialArgs       []string
		expectedArgs      []string
		description       string
	}{
		{
			name:              "single node shell command not modified",
			numberOfNodes:     1,
			role:              RoleMain,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"python -m dynamo.sglang"},
			expectedArgs:      []string{"python -m dynamo.sglang"},
			description:       "Single node should not modify shell commands",
		},
		{
			name:              "multinode shell command with regex injection",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"python -m dynamo.sglang"},
			expectedArgs:      []string{"python -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-test-service-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 2 --node-rank 0"},
			description:       "Shell commands should use regex injection for python commands",
		},
		{
			name:              "multinode shell command with complex pipeline",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"echo blah | wc -l && python -m dynamo.sglang && ls -al"},
			expectedArgs:      []string{"echo blah | wc -l && python -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-test-service-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 2 --node-rank 0 && ls -al"},
			description:       "Complex shell commands should inject flags only into python part",
		},
		{
			name:              "shell command worker with grove env vars",
			numberOfNodes:     3,
			role:              RoleWorker,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"python -m dynamo.sglang"},
			expectedArgs:      []string{"python -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-test-service-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 3 --node-rank $((GROVE_PCLQ_POD_INDEX + 1))"},
			description:       "Shell command worker should get grove env vars in node rank",
		},
		{
			name:              "shell command with LWS deployer",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &LWSMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"python -m dynamo.sglang"},
			expectedArgs:      []string{"python -m dynamo.sglang --dist-init-addr $(LWS_LEADER_ADDRESS):29500 --nnodes 2 --node-rank 0"},
			description:       "LWS shell commands should use LWS variables",
		},
		{
			name:              "shell command with pipes",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"python -m dynamo.sglang | tee /tmp/log"},
			expectedArgs:      []string{"python -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-test-service-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 2 --node-rank 0 | tee /tmp/log"},
			description:       "Shell commands with pipes should inject flags before pipe",
		},
		{
			name:              "shell command multiple args individual processing",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"echo start", "python -m dynamo.sglang", "echo done"},
			expectedArgs:      []string{"echo start", "python -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-test-service-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 2 --node-rank 0", "echo done"},
			description:       "Shell commands with multiple args should process each individually, modify only the python arg",
		},
		{
			name:              "shell command no sglang modules unchanged",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"echo hello", "python -m some.other.module"},
			expectedArgs:      []string{"echo hello", "python -m some.other.module"},
			description:       "Shell commands without sglang modules should remain unchanged (args stay separate)",
		},
		{
			name:              "shell command stops after first python injection",
			numberOfNodes:     2,
			role:              RoleLeader,
			multinodeDeployer: &GroveMultinodeDeployer{},
			initialCommand:    []string{"sh", "-c"},
			initialArgs:       []string{"python -m dynamo.sglang", "python -m dynamo.sglang --other-flags"},
			expectedArgs:      []string{"python -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-test-service-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 2 --node-rank 0", "python -m dynamo.sglang --other-flags"},
			description:       "Should stop processing after first successful python flag injection",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			container := &corev1.Container{
				Command: append([]string{}, tt.initialCommand...),
				Args:    append([]string{}, tt.initialArgs...),
			}

			require.NoError(t, backend.UpdateContainer(container, tt.numberOfNodes, tt.role, betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{}), "test-service", tt.multinodeDeployer, staticContainerGPUCount(0)))

			if !reflect.DeepEqual(container.Args, tt.expectedArgs) {
				t.Errorf("UpdateContainer() args = %v, want %v", container.Args, tt.expectedArgs)
			}

			expectedCommand := tt.initialCommand
			if !reflect.DeepEqual(container.Command, expectedCommand) {
				t.Errorf("UpdateContainer() should preserve shell command, got: %v, want: %v", container.Command, expectedCommand)
			}
		})
	}
}

func TestIsPythonCommand(t *testing.T) {
	tests := []struct {
		cmd      string
		expected bool
	}{
		// Base python commands
		{"python", true},
		{"python3", true},
		{"python2", true},
		{"python3.11", true},
		{"python2.7", true},
		{"python3.12.1", true},

		// Absolute paths
		{"/usr/bin/python", true},
		{"/usr/bin/python3", true},
		{"/usr/bin/python3.8", true},
		{"/usr/bin/python2.7", true},
		{"/opt/python/bin/python3.11", true},
		{"/usr/local/bin/python3.12.1", true},
		{"/home/user/.pyenv/shims/python3.9", true},
		{"./python3", true},
		{"../bin/python", true},
		{"bin/python3.10", true},

		// Invalid cases
		{"java", false},
		{"sh", false},
		{"node", false},
		{"python-config", false},          // hyphen makes it not a python interpreter
		{"/usr/bin/python-config", false}, // hyphen in absolute path
		{"", false},
		{"python ", false},          // space makes it invalid
		{"/usr/bin/python ", false}, // space in absolute path
		{"pythonx", false},          // extra characters
		{"/usr/bin/pythonx", false}, // extra characters in absolute path
		{"/usr/bin/", false},        // empty filename
		{"python/", false},          // directory, not executable
		{"/usr/bin/python/", false}, // directory path
	}

	for _, tt := range tests {
		t.Run(tt.cmd, func(t *testing.T) {
			result := isPythonCommand(tt.cmd)
			if result != tt.expected {
				t.Errorf("isPythonCommand(%q) = %v, want %v", tt.cmd, result, tt.expected)
			}
		})
	}
}

func TestSGLangBackend_GetMultinodeFlags(t *testing.T) {
	backend := &SGLangBackend{}

	tests := []struct {
		name               string
		numberOfNodes      int32
		role               Role
		multinodeDeployer  MultinodeDeployer
		expectedFlags      string
		expectedNeedsShell bool
		description        string
	}{
		{
			name:               "leader role never needs shell",
			numberOfNodes:      2,
			role:               RoleLeader,
			multinodeDeployer:  &MockShellDeployer{},
			expectedFlags:      "--dist-init-addr $(LEADER_HOST):29500 --nnodes 2 --node-rank 0",
			expectedNeedsShell: false,
			description:        "Leader should always use rank 0 and no shell interpretation",
		},
		{
			name:               "worker with simple deployer",
			numberOfNodes:      3,
			role:               RoleWorker,
			multinodeDeployer:  &MockSimpleDeployer{},
			expectedFlags:      "--dist-init-addr leader.example.com:29500 --nnodes 3 --node-rank 1",
			expectedNeedsShell: false,
			description:        "Simple deployer should not need shell interpretation",
		},
		{
			name:               "worker with shell deployer",
			numberOfNodes:      2,
			role:               RoleWorker,
			multinodeDeployer:  &MockShellDeployer{},
			expectedFlags:      "--dist-init-addr $(LEADER_HOST):29500 --nnodes 2 --node-rank $(WORKER_INDEX)",
			expectedNeedsShell: true,
			description:        "Shell deployer should need shell interpretation for workers",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			flags, needsShell := backend.getMultinodeFlags(tt.numberOfNodes, tt.role, "test-service", tt.multinodeDeployer, false)

			if flags != tt.expectedFlags {
				t.Errorf("getMultinodeFlags() flags = %q, want %q", flags, tt.expectedFlags)
			}

			if needsShell != tt.expectedNeedsShell {
				t.Errorf("getMultinodeFlags() needsShell = %v, want %v", needsShell, tt.expectedNeedsShell)
			}
		})
	}
}

func TestSGLangBackend_ProbeRemoval(t *testing.T) {
	backend := &SGLangBackend{}

	tests := []struct {
		name                string
		numberOfNodes       int32
		role                Role
		multinodeDeployer   MultinodeDeployer
		expectProbesRemoved bool
	}{
		{
			name:                "single node does not remove probes",
			numberOfNodes:       1,
			role:                RoleMain,
			multinodeDeployer:   &GroveMultinodeDeployer{},
			expectProbesRemoved: false,
		},
		{
			name:                "multinode leader does not remove probes",
			numberOfNodes:       2,
			role:                RoleLeader,
			multinodeDeployer:   &GroveMultinodeDeployer{},
			expectProbesRemoved: false,
		},
		{
			name:                "multinode worker removes probes",
			numberOfNodes:       2,
			role:                RoleWorker,
			multinodeDeployer:   &GroveMultinodeDeployer{},
			expectProbesRemoved: true,
		},
		{
			name:                "multinode main role does not remove probes",
			numberOfNodes:       2,
			role:                RoleMain,
			multinodeDeployer:   &GroveMultinodeDeployer{},
			expectProbesRemoved: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			livenessProbe := &corev1.Probe{InitialDelaySeconds: 30}
			readinessProbe := &corev1.Probe{InitialDelaySeconds: 10}
			startupProbe := &corev1.Probe{InitialDelaySeconds: 5}

			container := &corev1.Container{
				Args:           []string{"python -m dynamo.sglang"},
				LivenessProbe:  livenessProbe,
				ReadinessProbe: readinessProbe,
				StartupProbe:   startupProbe,
			}

			require.NoError(t, backend.UpdateContainer(container, tt.numberOfNodes, tt.role, betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{}), "test-service", tt.multinodeDeployer, staticContainerGPUCount(0)))

			if tt.expectProbesRemoved {
				if container.LivenessProbe != nil {
					t.Errorf("Expected LivenessProbe to be removed, but it was not")
				}
				if container.ReadinessProbe != nil {
					t.Errorf("Expected ReadinessProbe to be removed, but it was not")
				}
				if container.StartupProbe != nil {
					t.Errorf("Expected StartupProbe to be removed, but it was not")
				}
			} else {
				if container.LivenessProbe == nil {
					t.Errorf("Expected LivenessProbe to be preserved, but it was removed")
				}
				if container.ReadinessProbe == nil {
					t.Errorf("Expected ReadinessProbe to be preserved, but it was removed")
				}
				if container.StartupProbe == nil {
					t.Errorf("Expected StartupProbe to be preserved, but it was removed")
				}
			}
		})
	}
}

func TestSGLangBackend_UpdateContainer_UseAsCompilationCache(t *testing.T) {
	backend := &SGLangBackend{}

	tests := []struct {
		name                       string
		component                  *v1alpha1.DynamoComponentDeploymentSharedSpec
		volumeMounts               []corev1.VolumeMount
		expectNoEnvVarChanges      bool
		expectLoggedPartialSupport bool
	}{
		{
			name: "SGLang backend with useAsCompilationCache volume mount",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "sglang-cache",
						MountPoint:            "/cache/sglang",
						UseAsCompilationCache: true,
					},
				},
			},
			volumeMounts:               []corev1.VolumeMount{},
			expectNoEnvVarChanges:      true, // SGLang doesn't set env vars yet
			expectLoggedPartialSupport: true,
		},
		{
			name: "SGLang backend with useAsCompilationCache at custom volume mount",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "custom-cache",
						MountPoint:            "/custom/cache/path",
						UseAsCompilationCache: true,
					},
				},
			},
			volumeMounts:               []corev1.VolumeMount{},
			expectNoEnvVarChanges:      true, // SGLang doesn't set env vars yet
			expectLoggedPartialSupport: true,
		},
		{
			name: "SGLang backend without useAsCompilationCache volume mount",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:       "regular-volume",
						MountPoint: "/data",
					},
				},
			},
			volumeMounts:               []corev1.VolumeMount{},
			expectNoEnvVarChanges:      true,
			expectLoggedPartialSupport: false,
		},
		{
			name: "SGLang backend with no volume mounts",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				VolumeMounts: nil,
			},
			volumeMounts:               []corev1.VolumeMount{},
			expectNoEnvVarChanges:      true,
			expectLoggedPartialSupport: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create a container with initial state including volume mounts
			container := &corev1.Container{
				Env:          []corev1.EnvVar{},
				VolumeMounts: tt.volumeMounts,
			}

			// Store original env vars for comparison
			originalEnvCount := len(container.Env)

			// Call UpdateContainer (single node to avoid multinode logic)
			require.NoError(t, backend.UpdateContainer(container, 1, RoleMain, betaComponent(t, tt.component), "test-service", &GroveMultinodeDeployer{}, staticContainerGPUCount(0)))

			if tt.expectNoEnvVarChanges {
				// Check that no new environment variables were added
				if len(container.Env) != originalEnvCount {
					t.Errorf("Expected no environment variable changes, but env count changed from %d to %d", originalEnvCount, len(container.Env))
				}
			}
		})
	}
}

func TestSGLangEnvironmentLookups(t *testing.T) {
	for _, test := range []struct {
		name         string
		origin       string
		general      []corev1.EnvVar
		env          []corev1.EnvVar
		nativeWorker bool
		authoredPort bool
		gpus         int64
		gpuError     bool
		wantBase     int32
		wantCount    int
		wantError    string
	}{
		{name: "explicit exporter does not add rank ports", origin: "1.9.0", gpuError: true, authoredPort: true, wantBase: 30500, wantCount: 1},
		{name: "engine validates its own port", origin: "1.9.0", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "70000"}}, gpuError: true},
		{name: "legacy literals retain ports", origin: "1.7.0", gpus: 4, wantBase: 19090, wantCount: 4},
		{name: "semantic literals retain ports", gpus: 4, wantBase: 19090, wantCount: 4},
		{name: "general lookup reads the final topological order", general: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "$(BASE)"}}, env: []corev1.EnvVar{{Name: "BASE", Value: "30500"}}, gpus: 4, wantBase: 30500, wantCount: 4},
		{name: "lookup uses expansion time", env: []corev1.EnvVar{{Name: "BASE", Value: "30500"}, {Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "$(BASE)"}, {Name: "BASE", Value: "30600"}}, gpus: 4, wantBase: 30500, wantCount: 4},
		{name: "local forward reference stays optimistic", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "$(BASE)"}, {Name: "BASE", Value: "30500"}}, gpuError: true, wantBase: 19090, wantCount: 1},
		{name: "unknown Grove input stays optimistic", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "$(GROVE_PCSG_POD_INDEX)"}}, gpuError: true, wantBase: 19090, wantCount: 1},
		{name: "unknown ConfigMap base stays optimistic", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Name: "settings", Key: "port"}}}}, gpuError: true, wantBase: 19090, wantCount: 1},
		{name: "unknown Secret alias shadows an earlier literal", env: []corev1.EnvVar{{Name: "BASE", Value: "30500"}, {Name: "BASE", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Name: "settings", Key: "port"}}}, {Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "$(BASE)"}}, gpuError: true, wantBase: 19090, wantCount: 1},
		{name: "unknown enable does not reject possible excess ranks", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_ENABLE", Value: "$(GROVE_ENABLE)"}}, gpus: 16, wantBase: 19090, wantCount: 8},
		{name: "unknown exporter does not reject possible range overflow", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_EXPORTER", Value: "$(PROVIDER_EXPORTER)"}, {Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "65535"}}, gpus: 4, wantBase: 65535, wantCount: 1},
		{name: "escaped reference is a known invalid number", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "$$(BASE)"}}, wantError: "not a number"},
		{name: "known invalid base still fails", env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "70000"}}, wantError: "outside the port range"},
		{name: "compute-only native worker retains authored ports", nativeWorker: true, env: []corev1.EnvVar{{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "30500"}}, gpuError: true, wantBase: 30500, wantCount: 1},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Author telemetry inputs without expanding or flattening their source lists")
			origin := test.origin
			if origin == "" {
				origin = "1.8.0"
			}
			env := append([]corev1.EnvVar{{Name: "NIXL_TELEMETRY_ENABLE", Value: "y"}, {Name: "NIXL_TELEMETRY_EXPORTER", Value: "prometheus"}}, test.env...)
			template := &corev1.PodTemplateSpec{Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
				Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "engine:1.8.0", Command: []string{"python3", "-m", "dynamo.sglang"}, Env: env}}}}
			component := v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker, PodTemplate: template}
			role, nodes := RoleMain, int32(1)
			if test.authoredPort || test.nativeWorker {
				template.Spec.Containers[0].Ports = []corev1.ContainerPort{{Name: commonconsts.DynamoNixlPortName, ContainerPort: 30500}}
			}
			if test.nativeWorker {
				template.Spec.Containers[0].Command = []string{"python3", "-m", "sglang.launch_server"}
				leader := template.DeepCopy()
				leader.Spec.InitContainers = []corev1.Container{{Name: "runtime", Image: "runtime:1.8.0", RestartPolicy: new(corev1.ContainerRestartPolicyAlways)}}
				component.PodTemplate = nil
				component.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
				component.Roles = []v1beta1.ComponentRoleSpec{{Name: "leader", PodTemplate: leader}, {Name: "worker", PodTemplate: template}}
				role, nodes = RoleWorker, 2
			}
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns",
				Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
				Spec:        v1beta1.DynamoGraphDeploymentSpec{BackendFramework: "sglang", Env: test.general, Components: []v1beta1.DynamoComponentDeploymentSharedSpec{component}}}
			original := dgd.DeepCopy()
			gpuCount := func() (int64, error) {
				if test.gpuError {
					return 0, errors.New("GPU resolution must not run for an unreadable base or native engine")
				}
				return test.gpus, nil
			}

			for _, provider := range []commonconsts.MultinodeDeploymentType{commonconsts.MultinodeDeploymentTypeGrove, commonconsts.MultinodeDeploymentTypeLWS} {
				t.Log("Read telemetry after the production provider entrypoint finalizes the environment", provider)
				var pod *corev1.PodSpec
				var err error
				if provider == commonconsts.MultinodeDeploymentTypeGrove {
					pod, err = GeneratePodSpecForComponent(&component, BackendFrameworkSGLang, nil, dgd, role, nodes, &configv1alpha1.OperatorConfiguration{}, provider, "worker", nil, gpuCount)
				} else {
					pod, err = GenerateBasePodSpec(&component, BackendFrameworkSGLang, nil, dgd.Name, dgd.Namespace, role, nodes, &configv1alpha1.OperatorConfiguration{}, provider, "worker", nil, gpuCount, GenerateBasePodSpecOptions{GeneralEnvironment: dgd.Spec.Env})
				}
				if test.wantError != "" {
					require.ErrorContains(t, err, test.wantError)
					continue
				}
				require.NoError(t, err)
				ports := map[string]int32{}
				for _, port := range pod.Containers[0].Ports {
					if port.Name == "nixl" || strings.HasPrefix(port.Name, "nixl-") {
						ports[port.Name] = port.ContainerPort
					}
				}
				require.Len(t, ports, test.wantCount)
				require.Equal(t, test.wantBase, ports["nixl"])
				for rank := 1; rank < test.wantCount; rank++ {
					require.Equal(t, test.wantBase+int32(rank), ports["nixl-"+strconv.Itoa(rank)])
				}
			}
			require.Equal(t, original, dgd)
		})
	}
}

func TestSGLangBackend_ReservesOneNixlExporterPortPerColocatedRank(t *testing.T) {
	backend := &SGLangBackend{}

	workerPorts := []corev1.ContainerPort{
		{Protocol: corev1.ProtocolTCP, Name: commonconsts.DynamoSystemPortName, ContainerPort: int32(commonconsts.DynamoSystemPort)},
		{Protocol: corev1.ProtocolTCP, Name: commonconsts.DynamoNixlPortName, ContainerPort: int32(commonconsts.DynamoNixlPort)},
	}
	frontendPorts := []corev1.ContainerPort{
		{Protocol: corev1.ProtocolTCP, Name: commonconsts.DynamoContainerPortName, ContainerPort: int32(commonconsts.DynamoServicePort)},
	}
	allEightPorts := map[string]int32{
		"nixl": 19090, "nixl-1": 19091, "nixl-2": 19092, "nixl-3": 19093,
		"nixl-4": 19094, "nixl-5": 19095, "nixl-6": 19096, "nixl-7": 19097,
	}
	firstFourPorts := map[string]int32{
		"nixl": 19090, "nixl-1": 19091, "nixl-2": 19092, "nixl-3": 19093,
	}

	tests := []struct {
		name               string
		ports              []corev1.ContainerPort
		telemetryEnable    string
		telemetryValueFrom *corev1.EnvVarSource
		telemetryExporter  string
		exporterAbsent     bool
		exporterValueFrom  *corev1.EnvVarSource
		telemetryPort      string
		portEmpty          bool
		portValueFrom      *corev1.EnvVarSource
		containerGPUs      int64
		expectedPorts      map[string]int32
		expectedError      string
	}{
		{
			name:            "one rank needs no extra port",
			ports:           workerPorts,
			telemetryEnable: "y",
			containerGPUs:   1,
			expectedPorts:   map[string]int32{"nixl": 19090},
		},
		{
			name:            "eight co-located ranks reserve eight ports",
			ports:           workerPorts,
			telemetryEnable: "y",
			containerGPUs:   8,
			expectedPorts:   allEightPorts,
		},
		{
			name:            "a non-y truthy enable value preserves the existing port declarations",
			ports:           workerPorts,
			telemetryEnable: "true",
			containerGPUs:   4,
			expectedPorts:   map[string]int32{"nixl": 19090},
		},
		{
			name:            "a leading-space enable value is rejected",
			ports:           workerPorts,
			telemetryEnable: " y",
			containerGPUs:   -1,
			expectedError:   "not a boolean value recognized by NIXL",
		},
		{
			name:            "a malformed enable value is rejected",
			ports:           workerPorts,
			telemetryEnable: "maybe",
			containerGPUs:   -1,
			expectedError:   "not a boolean value recognized by NIXL",
		},
		{
			name:            "more ranks than the reserved range is rejected",
			ports:           workerPorts,
			telemetryEnable: "y",
			containerGPUs:   16,
			expectedError:   "16 co-located GPUs each need a NIXL exporter port",
		},
		{
			name:            "the operator default of disabled telemetry reserves nothing",
			ports:           workerPorts,
			telemetryEnable: "n",
			containerGPUs:   -1,
			expectedPorts:   map[string]int32{"nixl": 19090},
		},
		{
			name:            "a frontend shares the backend framework but declares no NIXL port",
			ports:           frontendPorts,
			telemetryEnable: "y",
			containerGPUs:   -1,
			expectedPorts:   map[string]int32{},
		},
		{
			name:  "a sourced enable value reserves the range it cannot read",
			ports: workerPorts,
			telemetryValueFrom: &corev1.EnvVarSource{
				ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
					Name: "telemetry",
					Key:  "nixl-enable",
				},
			},
			containerGPUs: 8,
			expectedPorts: allEightPorts,
		},
		{
			name:  "a sourced enable value reserves the whole range rather than refusing the deployment",
			ports: workerPorts,
			telemetryValueFrom: &corev1.EnvVarSource{
				ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
					Name: "telemetry",
					Key:  "nixl-enable",
				},
			},
			containerGPUs: 16,
			expectedPorts: allEightPorts,
		},
		{
			name:            "a sourced base the operator cannot declare is rejected",
			ports:           workerPorts,
			telemetryEnable: "y",
			portValueFrom: &corev1.EnvVarSource{
				ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
					Name: "telemetry",
					Key:  "nixl-port",
				},
			},
			containerGPUs: 4,
			expectedError: "cannot declare the exporter range",
		},
		{
			name:  "a sourced base is rejected even when the enable value is unreadable too",
			ports: workerPorts,
			telemetryValueFrom: &corev1.EnvVarSource{
				ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
					Name: "telemetry",
					Key:  "nixl-enable",
				},
			},
			portValueFrom: &corev1.EnvVarSource{
				ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
					Name: "telemetry",
					Key:  "nixl-port",
				},
			},
			containerGPUs: 8,
			expectedError: "cannot declare the exporter range",
		},
		{
			name:            "an overridden base moves every declared port with it",
			ports:           workerPorts,
			telemetryEnable: "y",
			telemetryPort:   "30500",
			containerGPUs:   4,
			expectedPorts: map[string]int32{
				"nixl": 30500, "nixl-1": 30501, "nixl-2": 30502, "nixl-3": 30503,
			},
		},
		{
			name: "a rank port written against another base moves with it too",
			ports: append(slices.Clone(workerPorts),
				corev1.ContainerPort{Protocol: corev1.ProtocolTCP, Name: "nixl-1", ContainerPort: 19091}),
			telemetryEnable: "y",
			telemetryPort:   "30500",
			containerGPUs:   4,
			expectedPorts: map[string]int32{
				"nixl": 30500, "nixl-1": 30501, "nixl-2": 30502, "nixl-3": 30503,
			},
		},
		{
			name:            "a base with no room for the range is rejected",
			ports:           workerPorts,
			telemetryEnable: "y",
			telemetryPort:   strconv.Itoa(maxTCPPort),
			containerGPUs:   4,
			expectedError:   "exceeds the maximum port",
		},
		{
			name:              "an uppercase exporter reserves no Prometheus rank ports",
			ports:             workerPorts,
			telemetryEnable:   "y",
			telemetryExporter: "PROMETHEUS",
			containerGPUs:     -1,
			expectedPorts:     map[string]int32{"nixl": 19090},
		},
		{
			name:              "another valid exporter reserves no Prometheus rank ports",
			ports:             workerPorts,
			telemetryEnable:   "y",
			telemetryExporter: "doca",
			containerGPUs:     -1,
			expectedPorts:     map[string]int32{"nixl": 19090},
		},
		{
			name:              "a whitespace-padded exporter reserves no Prometheus rank ports",
			ports:             workerPorts,
			telemetryEnable:   "y",
			telemetryExporter: "prometheus ",
			containerGPUs:     -1,
			expectedPorts:     map[string]int32{"nixl": 19090},
		},
		{
			name:            "no exporter selection reserves no additional ports",
			ports:           workerPorts,
			telemetryEnable: "y",
			exporterAbsent:  true,
			containerGPUs:   8,
			expectedPorts:   map[string]int32{"nixl": 19090},
		},
		{
			name:            "a sourced exporter reserves the range it cannot read",
			ports:           workerPorts,
			telemetryEnable: "y",
			exporterValueFrom: &corev1.EnvVarSource{
				ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
					Name: "telemetry",
					Key:  "nixl-exporter",
				},
			},
			containerGPUs: 16,
			expectedPorts: allEightPorts,
		},
		{
			name:            "a base padded with whitespace is rejected",
			ports:           workerPorts,
			telemetryEnable: "y",
			telemetryPort:   " 19090 ",
			containerGPUs:   4,
			expectedError:   `is set to " 19090 ", which is not a number`,
		},
		{
			name:            "a hexadecimal base moves every declared port with it",
			ports:           workerPorts,
			telemetryEnable: "y",
			telemetryPort:   "0x4A92",
			containerGPUs:   4,
			expectedPorts:   firstFourPorts,
		},
		{
			name:            "a base written as words is rejected",
			ports:           workerPorts,
			telemetryEnable: "y",
			telemetryPort:   "nineteen thousand",
			containerGPUs:   4,
			expectedError:   `is set to "nineteen thousand", which is not a number`,
		},
		{
			name:            "an empty base is rejected rather than read as the default",
			ports:           workerPorts,
			telemetryEnable: "y",
			portEmpty:       true,
			containerGPUs:   4,
			expectedError:   `is set to "", which is not a number`,
		},
		{
			name:            "an ephemeral base is rejected because it cannot be declared",
			ports:           workerPorts,
			telemetryEnable: "y",
			telemetryPort:   "0",
			containerGPUs:   4,
			expectedError:   "ephemeral port the operator cannot declare or scrape",
		},
		{
			name:            "a base past the maximum port is rejected",
			ports:           workerPorts,
			telemetryEnable: "y",
			telemetryPort:   "70000",
			containerGPUs:   4,
			expectedError:   "is set to 70000, which is outside the port range",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the container the way the component defaults do")
			telemetryPort := tt.telemetryPort
			switch {
			case tt.portValueFrom != nil || tt.portEmpty:
				// The API rejects a variable carrying both, so a sourced base has
				// no inline value for the operator to fall back on.
				telemetryPort = ""
			case telemetryPort == "":
				telemetryPort = strconv.Itoa(commonconsts.DynamoNixlPort)
			}
			telemetryExporter := tt.telemetryExporter
			if telemetryExporter == "" && tt.exporterValueFrom == nil {
				telemetryExporter = "prometheus"
			}
			env := []corev1.EnvVar{
				{Name: "DYN_SYSTEM_PORT", Value: strconv.Itoa(commonconsts.DynamoSystemPort)},
				{Name: "NIXL_TELEMETRY_ENABLE", Value: tt.telemetryEnable, ValueFrom: tt.telemetryValueFrom},
			}
			// Leave the exporter variable absent for the no-exporter case.
			if !tt.exporterAbsent {
				env = append(env, corev1.EnvVar{Name: "NIXL_TELEMETRY_EXPORTER", Value: telemetryExporter, ValueFrom: tt.exporterValueFrom})
			}
			env = append(env, corev1.EnvVar{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: telemetryPort, ValueFrom: tt.portValueFrom})
			container := &corev1.Container{
				Ports: slices.Clone(tt.ports),
				Env:   env,
			}

			t.Log("A negative GPU count marks the cases that must never resolve one")
			containerGPUCount := staticContainerGPUCount(tt.containerGPUs)
			if tt.containerGPUs < 0 {
				containerGPUCount = func() (int64, error) {
					return 0, errors.New("resolving the GPU count needs a Kubernetes client")
				}
			}

			err := backend.UpdateContainer(container, 1, RoleMain, betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{}), "test-service", &GroveMultinodeDeployer{}, containerGPUCount)
			if tt.expectedError != "" {
				t.Log("A range that cannot be declared is reported, not silently truncated")
				require.ErrorContains(t, err, tt.expectedError)
				return
			}
			require.NoError(t, err)

			t.Log("Every co-located rank has a port of its own, and no rank shares one")
			nixlPorts := map[string]int32{}
			seen := map[int32]string{}
			for _, port := range container.Ports {
				if !strings.HasPrefix(port.Name, commonconsts.DynamoNixlPortName) {
					continue
				}
				nixlPorts[port.Name] = port.ContainerPort
				if other, duplicate := seen[port.ContainerPort]; duplicate {
					t.Errorf("ports %q and %q both bind %d", other, port.Name, port.ContainerPort)
				}
				seen[port.ContainerPort] = port.Name
			}
			require.Equal(t, tt.expectedPorts, nixlPorts)

			t.Log("Every port declared for something other than NIXL keeps its number")
			// The NIXL ports move with an overridden base, so expectedPorts above is
			// what pins them; here only the ports the reservation must not touch.
			for _, port := range tt.ports {
				if strings.HasPrefix(port.Name, commonconsts.DynamoNixlPortName) {
					continue
				}
				require.Contains(t, container.Ports, port)
			}
			require.NotContains(t, seen, int32(commonconsts.DynamoSystemPort))
		})
	}
}
