# Kubernetes

This page covers the Helm chart in [charts/b70-serve](../charts/b70-serve): what a cluster needs, what the chart sets
up, and the values to change. The chart runs the same Docker image as the README's `docker run`, one model a release.

## What the cluster needs

- Nodes with B70 (or B65) cards on the `xe` kernel driver, with the GuC firmware the README asks for when a pod takes
  two cards.
- Intel's GPU device plugin ([intel-device-plugins-for-kubernetes](https://github.com/intel/intel-device-plugins-for-kubernetes)),
  which hands a pod its cards' device nodes. A card on the `xe` driver is the resource `gpu.intel.com/xe`; the plugin
  registers `gpu.intel.com/i915` only for cards on the older `i915` driver, which the B70 does not use. Leave the
  plugin's sharing at its default of one pod a card: the engine plans each card's whole memory.
- The model in a Hugging Face cache the pod can mount. The engine never downloads, so fetch the model (and its
  drafter) into that cache first, with `hf download` on the node or into the volume.

## What the chart sets up

A Deployment and a Service on port 8000. Each pod:

- runs `b70-serve <model>` with the flags the values give;
- takes `cards` cards from the device plugin, 1 or 2; with 2 it runs `--parallel tp` (`parallel` names another
  mode). A new pod needs the cards the old one holds, so the Deployment replaces pods with the Recreate strategy;
- mounts the Hugging Face cache at `/root/.cache/huggingface` (`HF_HOME`), from a PersistentVolumeClaim
  (`hfCache.existingClaim`) or a directory on the node (`hfCache.hostPath`);
- has three probes. The startup probe polls `GET /health`, which answers 503 while the model loads, for up to 10
  minutes (`probes.startup`), long enough for a first Qwen3.8-Flash-Next load that writes its `--weights-cache` entry
  (about 5 minutes). The liveness probe then polls `GET /health`, which answers 200 while the
  process answers. The readiness probe polls `GET /ready`, which answers 503 while the queue is full, so the Service
  sends new requests to another pod until a place frees.

## Values

| value | default | what it does |
|---|---|---|
| `image.repository`, `image.tag` | `urakozz/intel-arc-inference-server`, the chart's version | the image |
| `model` | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ` | the repo id in the cache, or a snapshot directory in the pod |
| `servedModelName` | the model's own | `--served-model-name` |
| `cards` | `1` | the cards a pod takes, 1 or 2 |
| `parallel` | `tp` | the mode with 2 cards (`--parallel`) |
| `gpuResource` | `gpu.intel.com/xe` | the device plugin's resource |
| `maxQueuedRequests` | unset | `--max-queued-requests`: with it, the request above the limit gets 429 with `Retry-After` |
| `requestTimeout` | `0` | `--request-timeout`, seconds; `0` is no limit |
| `apiKeySecret.name`, `apiKeySecret.key` | none, `api-key` | a Secret and its key holding the API key, passed as `B70_API_KEY` (out of the process list): a request with a wrong key gets 401, one without a key is served. The probes' `/health` and `/ready` are never checked |
| `extraArgs` | none | any other `b70-serve` flags, e.g. `["--prefix-split-last", "--metrics"]` |
| `hfCache.existingClaim`, `hfCache.hostPath` | none, `/var/lib/huggingface` | where the cache comes from: the claim when named, else the node's directory |
| `resources` | none | CPU and memory requests and limits; the chart adds the cards to the limits |
| `replicaCount` | `1` | pods, each with its own cards |

The routes, the queue limit and the timeout are described in
[17-running-models.md](17-running-models.md#health-readiness-and-limits).

## Memory

The prefix cache's `auto` size reads the node's memory, not the pod's limit. With a memory limit on the pod, pass
`--prefix-cache-gb` below that limit in `extraArgs`, or the cache can grow past it and the pod is killed for it.

## Install

```sh
helm install qwen4 charts/b70-serve --set model=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ \
  --set maxQueuedRequests=4 --set requestTimeout=600
```

With an API key from a Secret:

```sh
kubectl create secret generic b70-key --from-literal=api-key="$(head -c 24 /dev/urandom | base64)"
helm install qwen4 charts/b70-serve --set apiKeySecret.name=b70-key
```

Two cards:

```sh
helm install flash-next charts/b70-serve --set model=urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ --set cards=2
```
