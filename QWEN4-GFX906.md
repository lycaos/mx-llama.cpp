# Fork `lycaos/mx-llama.cpp` (`gfx906`)

Fork chirurgical de [`mxxm-t/mx-llama.cpp`](https://github.com/mxxm-t/mx-llama.cpp) (base `557a6068f`, amont `ggml-org/llama.cpp` `b12500`) destiné aux serveurs multi-GPU **AMD Radeon Instinct MI50 / MI60 (`gfx906`)** sous ROCm 7.2.1.

Image publiée automatiquement sur GHCR à chaque push sur la branche `gfx906` :

```
ghcr.io/lycaos/mx-llama.cpp:gfx906
```

Elle constitue un remplacement direct (*drop-in*) de `docker.io/mxxm/mx-llama.cpp:gfx906` : la couche d'exécution finale part exactement de `docker.io/mxxm/mx-llama.cpp:gfx906` (ROCm 7.2.1 + variables `GGML_ENABLE_CUSTOM_AR=1`, `HSA_FORCE_FINE_GRAIN_PCIE=1`, `GPU_MAX_HW_QUEUES=8`, `HSA_OVERRIDE_GFX_VERSION=9.0.6`, `LLAMA_ENABLE_MTP_OPT=1` pré-cuites) et n'y remplace que les binaires `llama-*` et bibliothèques `libggml*`/`libllama*`/`libmtmd*` compilés pour `AMDGPU_TARGETS=gfx906` avec la chaîne `mixa3607/rocm-gfx906:7.2.1-complete`.

---

## Ajouts par rapport à `mxxm-t/mx-llama.cpp` (`557a6068f`)

1. **Support complet de `Qwen4` (`qwen4exp`) + Vision + MTP + DFlash2** (cherry-picks ciblés depuis `ggml-org/llama.cpp`, adaptés à la base `b12500` en préservant 100 % des chemins spécifiques `mxxm` : `-sm tensor`, `q8_repack`, `LLAMA_PLE_SHARD`, `GGML_ENABLE_CUSTOM_AR`, `fc_hidden`, `llama_memory_rs_ring_active`) :
   - `#33626` `model: qwen4` (`qwen4exp` : MoE 128 experts top-8 + 1 partagé, hybride 30 couches Gated DeltaNet + 10 couches QSA full-attention + HyperConnections `hc=4` + PLE + MTP natif + vision `qwen3vl`)
   - `#33701` & `#33772` parser d'outils `qwen3-coder` (`tool_choice` nommé et chaînes vides `""`)
   - `#33702` & `#33778` optimisation MTP (`eh_proj` en un seul matmul + normalisation pleine largeur `hc*n_embd`)
   - `#33707` fusion CUDA/HIP 3-op `SIGMOID -> SCALE -> DSV4_HC_POST` pour `qwen4exp`
   - `#33786`, `#33853`, `#34461`, `#29286`, `#34916` vecteurs de contrôle, QKV fusionné, norme HyperConnection locale au device et validations PLE
   - `#34431`, `#34791`, `#33695` support DFlash2 (`erf` GELU + vocabulaire draft + Qwen4-35B-A3B) + repli automatique vers `'attn_input'` sur `qwen4exp` 40 couches lorsque la clé `dflash.target_layer_tap` est absente du GGUF draft.

2. **Correctif critique `LLAMA_PLE_SHARD=1` sur tables PLE `Q8_0` / K-quants / float (`ggml/src/ggml-cuda/getrows.cu`)** :
   - Dans `mxxm` `557a6068f` (commit `51b31fc47`), seules les bornes `(row_lo, n_rows)` du noyau `get_rows_cuda_kq_n` (`IQ4_NL` / `MXFP4` à super-blocs partiels) recevaient le masque de lignes shardées ; les chemins `get_rows_cuda_q` (`Q8_0`), `get_rows_cuda_kq` (`Q4_K..Q6_K`) et `get_rows_cuda_float` (`F16`/`BF16`/`F32`) lisaient l'indice global hors bornes (`GET_ROWS failed: an illegal memory access was encountered`).
   - Les bornes `(row_lo, n_rows)` sont désormais propagées uniformément à tous les noyaux `get_rows` CUDA/HIP, permettant le sharding VRAM `LLAMA_PLE_SHARD=1` à 100 % sur les quantifications `Q8_0` sans débordement en RAM système.

---

## Organisation des branches et mise à jour pour de futurs modèles

- **`master`** : miroir intact de `mxxm-t/mx-llama.cpp:master` (`557a6068f`) pour permettre un *Sync fork* GitHub sans conflit si l'amont publie de nouveaux commits.
- **`gfx906`** *(branche par défaut)* : branche de production intégrant les architectures additionnelles, correctifs et `.devops/gfx906.Dockerfile`. Tout `git push origin gfx906` déclenche `.github/workflows/build-gfx906.yml` et publie `:gfx906` ainsi qu'un tag immuable `:gfx906-<short_sha>`.

### Ajouter un nouveau modèle depuis `ggml-org/llama.cpp`

```bash
git fetch upstream master
git checkout gfx906
git cherry-pick <sha_pr_modele>
# Adapter si nécessaire aux signatures b12500 sans désactiver q8_repack / -sm tensor / CUSTOM_AR
git push origin gfx906
```

### Build local rapide avec Podman (sur `lycaos-server`)

```bash
podman build --network=host \
  --build-arg GIT_COMMIT="$(git rev-parse --short=9 HEAD)" \
  --build-arg GIT_COMMIT_FULL="$(git rev-parse HEAD)" \
  --build-arg GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD)" \
  --build-arg BUILT_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  -f .devops/gfx906.Dockerfile \
  -t ghcr.io/lycaos/mx-llama.cpp:gfx906 .
```
