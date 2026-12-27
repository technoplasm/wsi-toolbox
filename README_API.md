# WSI-toolbox API Guide

Reference for everything exported from `wsi_toolbox` (`import wsi_toolbox as wt`). The list below is the
package's `__all__`; if a name is not here it is not public. Usage-oriented docs are in
[README.md](README.md) (see [Python API](README.md#python-api)); 0.5 → 1.0 changes are in
[`_docs/migration-0.6.md`](_docs/migration-0.6.md).

```bash
pip install wsi-toolbox
```

## Public names

| Group | Names |
|-------|-------|
| Version | `__version__` |
| Defaults | `Defaults`, `defaults`, `get_defaults`, `set_default_preset`, `set_default_device`, `set_default_progress`, `set_default_cluster_cmap`, `set_verbose`, `resolve_preset`, `resolve_devices` |
| Progress | `ProgressEvent`, `ProgressSink`, `Reporter`, `Cancelled`, `UNSET`, `TqdmSink`, `RichSink`, `StreamlitSink`, `LoggingSink`, `MultiSink`, `NullSink`, `resolve_sink` |
| Commands | `CacheCommand`, `Wsi2HDF5Command` (deprecated alias), `FeatureExtractionCommand` (+ `TileEncoder`, `ACCEL_NAMES`), `AggregateCommand`, `ClusteringCommand`, `ClusterWithUmapCommand`, `UmapCommand`, `PCACommand`, `BasePreviewCommand`, `PreviewClustersCommand`, `PreviewScoresCommand`, `PreviewLatentPCACommand`, `PreviewLatentClusterCommand`, `PreviewAttentionCommand`, `ShowCommand`, `DziCommand`, `PyramidCommand` (+ `PyramidError`, `read_pyramid_info`; `VipsError` / `vips_available` kept as old names) |
| Result types | `CacheResult`, `Wsi2HDF5Result` (deprecated alias), `FeatureExtractResult`, `AggregateResult`, `ClusteringResult`, `ClusterWithUmapResult`, `UmapResult`, `PCAResult`, `PreviewAttentionResult`, `ShowResult`, `DziResult`, `PyramidInfo`, `PyramidResult` |
| WSI files | `WSIFile`, `PyramidalWSIFile`, `NativeLevel`, `OpenSlideFile`, `PyramidalTiffFile`, `ISyntaxFile`, `StandardImage`, `create_wsi_file`, `find_wsi_for_h5` |
| DZI serving | `DziGenerator`, `DziLayout`, `DziTileNotFound`, `encode_tile` |
| Region reads | `read_region_at_mpp` |
| Patch readers | `PatchReader`, `WSIPatchReader`, `CachePatchReader`, `PrefetchReader`, `get_patch_reader` |
| Presets | `TilePreset`, `TileHead`, `get_tile_preset`, `PRESET_NAMES`, `PRESET_ALIASES`, `PRESET_NORMALIZATION`, `PRESET_EXTRACT_FN`, `create_preset_model`, `SLIDE_PRESET_NAMES`, `SLIDE_PRESET_TILE_SOURCES`, `create_slide_preset_model`, `aggregate_slide` |
| Utilities | `leiden_cluster`, `reorder_clusters_by_pca`, `rename_namespace`, `remove_namespace` |

## Defaults

Process-wide defaults, read by commands when an argument is `None` / not given. **Nothing in the library writes
them**; only the `set_default_*` functions do. Services should pass `preset=` / `device=` / `on_progress=`
explicitly and leave the defaults alone.

```python
class Defaults(BaseModel):
    preset: str | TilePreset | None = None   # commands raise ValueError when both this and preset= are unset
    device: str = "auto"
    progress: str | ProgressSink | None = "tqdm"
    cluster_cmap: str = "tab20"
    verbose: bool = True

defaults: Defaults                                   # the instance
get_defaults() -> Defaults
set_default_preset(preset: str | TilePreset)         # name must be in PRESET_NAMES
set_default_device(device: str)                      # 'auto' | 'cpu' | 'cuda' | 'cuda:0' | 'cuda:0,1'
set_default_progress(progress: str | ProgressSink | None)   # 'tqdm' | 'rich' | 'streamlit' | 'logging' | 'none', a callable, or None
set_default_cluster_cmap(cmap_name: str)
set_verbose(verbose: bool)

resolve_preset(preset: str | TilePreset | None) -> TilePreset   # None -> defaults.preset; ValueError if unset
resolve_devices(device: str | None = None) -> list[str]        # None -> defaults.device; e.g. ['cuda:0', 'cuda:1'] or ['cpu']
```

```python
import wsi_toolbox as wt

wt.set_default_preset('uni2')
wt.set_default_device('cuda:0')
wt.set_default_progress('rich')
```

## Progress

Commands emit `ProgressEvent`s through a `Reporter`; a *sink* (any `Callable[[ProgressEvent], None]`) displays
them. Sinks are stateful — create a fresh one per command call.

```python
@dataclass(frozen=True, slots=True)
class ProgressEvent:
    phase: str            # stage name, e.g. "Processing patches"
    n: int                # progress within the phase
    total: int | None     # phase size, None if unknown
    elapsed: float        # seconds since the command started
    message: str = ""     # supplementary text (tqdm postfix)
    done: bool = False    # True only on the final event
    fraction -> float | None   # property: n / total clamped to [0, 1]

ProgressSink = Callable[[ProgressEvent], None]

class Cancelled(Exception): ...   # raised by commands when should_cancel() returns True (after cleanup)

UNSET   # sentinel: "on_progress not given" (-> defaults.progress) as opposed to None (silent)
```

### Sinks

| Sink | Constructor | Behaviour |
|------|-------------|-----------|
| `TqdmSink` | `TqdmSink(**tqdm_kwargs)` | One tqdm bar per phase; `message` as postfix. Default |
| `RichSink` | `RichSink(console=None)` | `rich.progress`, one task per phase. Used by the CLI |
| `StreamlitSink` | `StreamlitSink(container=None)` | `st.progress` per phase inside `container` (default: main page) |
| `LoggingSink` | `LoggingSink(logger=None, every=5.0, level=logging.INFO)` | Logs `phase [n/total] message`; phase changes always, advances at most every `every` seconds, `Done (Xs)` at the end |
| `MultiSink` | `MultiSink(*sinks)` | Forwards every event to all sinks (`None`s are skipped) |
| `NullSink` | `NullSink()` | Discards events |

```python
resolve_sink(name_or_sink: str | ProgressSink | None) -> ProgressSink | None
# 'tqdm' | 'rich' | 'streamlit' | 'logging' -> new instance; 'none' or None -> None; callable -> itself
```

### Reporter

The object commands use internally. Public so that composite pipelines can feed several commands' `_run(...,
reporter)` one continuous stream, and so custom code can emit the same events.

```python
class Reporter:
    def __init__(self, on_progress: ProgressSink | None, should_cancel: Callable[[], bool] | None = None,
                 *, min_interval: float = 0.0): ...
    def phase(self, name: str, total: int | None = None, message: str = "") -> None   # new phase, n=0, checks cancel
    def advance(self, n: int = 1, message: str | None = None) -> None                  # n += n, emit (throttled), checks cancel
    def set_message(self, message: str) -> None
    def check_cancel(self) -> None                 # raises Cancelled
    def iter(self, iterable, *, total: int | None = None) -> Iterator   # tqdm(iterable) equivalent
    def finish(self) -> None                       # emits done=True
    elapsed: float; current_phase: str             # properties
    # context manager: finish() on normal exit, nothing on exception
```

## Commands

All commands: configuration in `__init__`, execution in `__call__`, a Pydantic result back. Every `__call__`
(except `ShowCommand`) takes two keyword-only arguments:

- `on_progress: ProgressSink | None = UNSET` — not given → `resolve_sink(defaults.progress)`; `None` → silent
- `should_cancel: Callable[[], bool] | None = None` — polled at phase boundaries and inside long loops; `True` → `Cancelled`

The phase names each command emits are tabulated in [README.md](README.md#phase-names).

### FeatureExtractionCommand

Extract per-patch features with a tile foundation model, from a patch cache if present or straight from the
WSI. **CLI:** `wt extract`.

```python
wt.FeatureExtractionCommand(
    model: str,                              # HDF5 storage key (required), e.g. 'uni2' or 'uni_224'
    preset: str | TilePreset | None = None,  # foundation model; None -> defaults.preset (ValueError if unset)
    device: str | None = None,               # None -> defaults.device
    batch_size: int = 256,
    with_latent: bool = False,               # deprecated: same as adding 'latent' to outputs (warns)
    overwrite: bool = False,
    patch_size: int = 256,
    target_mpp: float = 0.5,
    prefetch: int = 1,
    white_detector: Callable[[np.ndarray], bool] | None = None,
    read_workers: int | None = None,         # WSI read threads; None -> min(4, CPUs / 2)
    accel: str = 'none',                     # 'none' | 'compile' | 'graphs' for the encoder the command builds itself
    encoder: TileEncoder | None = None,      # reuse a prebuilt encoder (then preset/device must be None, accel 'none')
    outputs: tuple[str, ...] | None = None,  # None -> preset.default_outputs (('cls',)); e.g. ('cls', 'proj')
)
cmd(hdf5_path: str, wsi_path: str | None = None, *, on_progress=UNSET, should_cancel=None) -> FeatureExtractResult
```

Outputs, all from one forward pass (`model` = the storage key):

| output | written to | presets |
|---|---|---|
| `cls` | `{model}/features` + `{model}/coordinates` | all (with `extract_fn`: what it returns) |
| `latent` | `{model}/latent_features` (float16 patch tokens) | without `extract_fn`; only together with `cls` |
| head, e.g. `proj` | `{model}{key_suffix}/features` + its own `coordinates` copy | the preset's `heads` (`conch15`: `proj` → `{model}_768`, 768 dims; `virchow` / `virchow2`: `concat` → `{model}_2560`, 2560 dims) |

Anything else raises `ValueError` listing `preset.output_names`. Each features group gets the attrs `preset`
(preset name), `output` (`'cls'` / head name, e.g. `'proj'`, `'concat'`), `patch_count`, `accel` and the reader
metadata. All requested features present → skipped; some present → `ValueError` naming them unless
`overwrite=True`, which rewrites all of them. A cancelled / failed run removes every dataset it was going to write. The deprecated preset name
`'conch15_768'` resolves to `conch15` with `outputs=('proj',)` written to `{model}/features` itself (no suffix), so
`model='conch15_768'` lands where it always did, with attrs `preset='conch15'`, `output='proj'`.

`FeatureExtractResult`: `feature_dim` (of the first non-latent output), `feature_dims` (`{output: dim}`),
`patch_count`, `total_patches`, `total_batches`, `elapsed`, `batch_time_mean`, `batch_time_std`, `model`,
`outputs` (list), `with_latent` (= `'latent' in outputs`), `accel`, `skipped`; `.summary()` gives a one-line
string. `accel` (also written to the H5 group attrs) is what actually ran: `'none'` when a compiled mode was
requested on the CPU.

#### TileEncoder

The loaded tile model(s) plus the acceleration choice. `FeatureExtractionCommand` builds one per call unless
you pass `encoder=`; build it once in a long-lived process so `torch.compile` runs once, not per slide.

```python
wt.TileEncoder(
    preset: str | TilePreset | None = None,  # None -> defaults.preset
    device: str | None = None,               # None -> defaults.device; 'cuda:0,1' -> one model copy per GPU
    *,
    accel: str = 'none',                     # 'none' (eager) | 'compile' (torch.compile, dynamic=False)
                                             # | 'graphs' (+ mode='reduce-overhead', CUDA graphs); CUDA only
    buckets: tuple[int, ...] = (64, 128, 256, 512),  # batch shapes the compiled model is specialised for
    outputs: tuple[str, ...] | None = None,  # None -> preset.default_outputs; must match the command's outputs
    with_latent: bool = False,               # deprecated: adds 'latent' to outputs
)
enc.preset: TilePreset
enc.outputs: tuple[str, ...]                 # validated, in preset.output_names order
enc.with_latent: bool                        # 'latent' in enc.outputs
enc.devices: list[str]
enc.accel: str                               # what actually runs ('none' on the CPU)
enc.feature_dim: int | None                  # first non-latent output; known after warmup() / the first encode()
enc.warmup(patch_size: int = 256) -> None    # compile every bucket shape now (no-op for 'none')
enc.encode(batch: np.ndarray) -> dict[str, np.ndarray]  # uint8 (n, H, W, 3) -> {output: array}
                                             # 'cls' / heads float32 (n, dim), 'latent' float16 (n, tokens, dim)
enc.close() -> None                          # also a context manager
```

`encode` returned a `(features, latent | None)` tuple before `outputs=` existed; it now returns a dict keyed by
output name (`enc.encode(b)['cls']` is the old `features`). The whole `preset.outputs(...)` call, heads included,
is what `torch.compile` compiles. `encode` is thread-safe (one lock per device; CUDA graphs use static buffers). With `accel != 'none'` each
batch is padded to the smallest bucket >= its size (larger batches: chunks of the largest bucket) by repeating
the last patch, and the padding is sliced off again. The command never closes an encoder it was given.

```python
with wt.TileEncoder('gigapath-flash', device='cuda', accel='graphs') as enc:
    enc.warmup()
    cmd = wt.FeatureExtractionCommand(model='gigapath-flash', encoder=enc, batch_size=512)
    for slide in slides:
        cmd(slide.with_suffix('.h5'), wsi_path=slide, on_progress=None)
```

```python
import wsi_toolbox as wt

cmd = wt.FeatureExtractionCommand(model='uni2', preset='uni2', device='cuda:0', batch_size=256)
result = cmd('output.h5', wsi_path='input.ndpi', on_progress=wt.RichSink())
if not result.skipped:
    print(result.summary())
```

Cancellation is checked after every batch; on `Cancelled` the partial `features` / `coordinates` datasets are
removed before the exception propagates.

### CacheCommand

Cache tile patches from a WSI into `cache/{patch_size}/` in the HDF5 file. Optional: extraction can read the WSI
directly. **CLI:** `wt cache`. `Wsi2HDF5Command` / `Wsi2HDF5Result` are deprecated aliases.

```python
wt.CacheCommand(patch_size=256, target_mpp=0.5, rows_per_read=4, engine='auto', overwrite=False, white_detector=None)
cmd(input_path: str, output_path: str, *, on_progress=UNSET, should_cancel=None) -> CacheResult
```

`CacheResult`: `mpp`, `target_mpp`, `level_used`, `patch_count`, `patch_size`, `cols`, `rows`, `output_path`, `skipped`. Cancellation is checked after every row strip; the
partial cache is removed.

### AggregateCommand

Run a slide-level aggregator (`'titan'`, `'prism'`, `'feather-*'`) over tile features, writing
`{tile_model}/aggregates/{slide_preset}/feature`. **CLI:** `wt aggregate` (`--slide-preset`, default `titan`).

| slide preset | tile source `(preset, output)` | slide feature |
|---|---|---|
| `titan` | `('conch15', 'proj')` (e.g. `conch15_768`; patches 512 px at 0.5 mpp) | 768, uses the coordinates and `patch_size` |
| `prism` | `('virchow', 'concat')` (e.g. `virchow_2560`; patches 224 px at 0.5 mpp) | 1280 (`image_embedding`), no coordinates |
| `feather-conch15` | `('conch15', 'proj')` | 512, no coordinates |
| `feather-uni` | `('uni', 'cls')` | 512, no coordinates |
| `feather-uni2` | `('uni2', 'cls')` | 512, no coordinates |

```python
wt.AggregateCommand(slide_preset: str, tile_model: str, device: str | None = None, overwrite=False,
                    with_attention=False, attention_layer=-1)
cmd(hdf5_path: str, *, on_progress=UNSET, should_cancel=None) -> AggregateResult
```

`AggregateResult`: `slide_preset`, `tile_model`, `target_path`, `feature_dim`, `n_patches`, `skipped`, `attention_path`, `attention_layer`. Use
`wsi_toolbox.presets.slide.resolve_tile_model(hdf5_path, slide_preset)` to find the compatible `tile_model`
automatically (raises when 0 or more than one group is compatible). The model runs in float32 on one device; the
command calls `aggregate_slide(slide_preset, model, features, coords, patch_size_lv0)` (see Presets).

A FEATHER preset raises `ValueError` for features of another tile encoder (`check_tile_source`, see Presets).

`with_attention=True` (`'titan'`, `'feather-*'`; `ValueError` for `'prism'`) saves the attention over the patches in
`{tile_model}/aggregates/{slide_preset}/attention`, from the forward pass that gives the embedding
(`aggregate_slide_with_attention`, see Presets; layout in README.md). `attention_layer` is TITAN's self-attention layer,
zero-based (-1: the last). A file with only the embedding is computed again; saved attention of another layer raises
`ValueError` unless `overwrite=True`. `overwrite=True` without `with_attention` removes the saved attention, since it no
longer belongs to the embedding. TITAN with `with_attention` refuses all-zero feature rows and patches in one grid cell
(TITAN itself drops the former and sums the latter).

### ClusteringCommand

Leiden clustering of features. **CLI:** `wt cluster`.

```python
wt.ClusteringCommand(
    model: str,
    resolution: float = 1.0,
    namespace: str | None = None,             # None -> 'default' (single file) or 'a+b+c' (multi-file)
    parent_filters: list[list[int]] | None = None,   # sub-clustering, e.g. [[1, 2, 3]]
    sort_clusters: bool = True,               # reorder cluster ids by PCA
    overwrite: bool = False,
    seed: int | None = 42,                    # Leiden + PCA seed; None -> differs per run. Saved as attrs['seed']
)
cmd(hdf5_paths: str | list[str], *, on_progress=UNSET, should_cancel=None) -> ClusteringResult
```

`ClusteringResult`: `cluster_count`, `feature_count`, `target_path`, `skipped`.

### UmapCommand

UMAP projection of features. **CLI:** `wt umap`.

```python
wt.UmapCommand(model: str, namespace=None, parent_filters=None, n_components=2, n_neighbors=15,
               min_dist=0.1, metric='euclidean', overwrite=False, seed=None)
# seed: UMAP random_state. None (default) -> parallel, coordinates differ per run. An int -> reproducible,
#       but umap-learn runs single-threaded (3-4x slower on 80k patches). Saved as attrs['seed']
cmd(hdf5_paths: str | list[str], *, on_progress=UNSET, should_cancel=None) -> UmapResult
cmd.get_embeddings() -> np.ndarray     # (N, n_components) after a run
```

`UmapResult`: `n_samples`, `n_components`, `namespace`, `target_path`, `skipped`.

### ClusterWithUmapCommand

`UmapCommand` then `ClusteringCommand` through **one** progress stream (a single `Reporter`, a single `done`).

```python
wt.ClusterWithUmapCommand(umap_cmd: UmapCommand, cluster_cmd: ClusteringCommand)
cmd(hdf5_paths: str | list[str], *, on_progress=UNSET, should_cancel=None) -> ClusterWithUmapResult
```

`ClusterWithUmapResult`: `umap_target_path`, `cluster_target_path`, `n_samples`, `cluster_count`,
`umap_skipped`, `cluster_skipped`.

### PCACommand

PCA scores of features. **CLI:** `wt pca`.

```python
wt.PCACommand(model: str, n_components: int = 2, namespace=None, parent_filters=None, scaler='minmax', overwrite=False,
              seed=42)
cmd(hdf5_paths: str | list[str], *, on_progress=UNSET, should_cancel=None) -> PCAResult
```

`PCAResult`: `n_samples`, `n_components`, `namespace`, `target_path`, `skipped`.

### Preview commands

Thumbnail overlays. All subclass `BasePreviewCommand` and return a `PIL.Image.Image`. They need the patch
images: `cache/{patch_size}/` in the file or the original WSI next to it (same stem).

```python
wt.BasePreviewCommand(model: str, size=64, font_size=16, rotate=False, patch_size: int | None = None)
cmd(hdf5_path: str, *, on_progress=UNSET, should_cancel=None, **prepare_kwargs) -> PIL.Image.Image

wt.PreviewClustersCommand(...)(hdf5_path, namespace='default', filter_path='')                      # wt preview
wt.PreviewScoresCommand(...)(hdf5_path, score_name='pca1', namespace='default', filter_path='',
                             cmap_name='jet', invert=False)                                        # wt preview-score
wt.PreviewLatentPCACommand(..., seed=42)(hdf5_path, alpha=0.5)                                   # seed: the PCA
wt.PreviewLatentClusterCommand(...)(hdf5_path, alpha=0.5)
```

### PreviewAttentionCommand

Heatmaps of the attention saved by `AggregateCommand(with_attention=True)` over the slide thumbnail. Loads no model;
the HDF5 file is only read, and the thumbnail comes from the WSI. **CLI:** `wt preview-attention`.

```python
wt.PreviewAttentionCommand(slide_preset='titan',             # 'titan' or 'feather-*'
                           tile_model: str | None = None,    # None -> the only group with saved attention
                           cmap='jet', alpha=0.5, normalization='percentile',   # or 'minmax'
                           thumbnail_size=1024, overwrite=False)               # longest side of the thumbnail
cmd(hdf5_path: str, output_dir=None, wsi_path=None, *, on_progress=UNSET, should_cancel=None) -> PreviewAttentionResult
```

`output_dir=None` writes to `{stem}_{slide_preset}_attention` next to the file; a non-empty output directory needs
`overwrite=True`. `wsi_path=None` takes the WSI with the same stem next to the file (`find_wsi_for_h5`), else raises
`FileNotFoundError`. Progress phases: "Loading attention" -> "Rendering heads" (one step per head) -> "Writing
overview".

`PreviewAttentionResult`: `slide_preset`, `tile_model`, `attention_path`, `hdf5_path`, `output_dir`,
`self_overview_path` (None for FEATHER), `pool_overview_path`, `thumbnail_path`, `n_patches`, `self_heads`,
`pool_heads`, `layer` (TITAN's, zero-based; None for FEATHER).

### ShowCommand

Print the HDF5 structure. **CLI:** `wt show`. No progress arguments.

```python
wt.ShowCommand(verbose: bool = False)
cmd(hdf5_path: str) -> ShowResult      # patch_count, patch_size, models, namespaces
```

### DziCommand

Export a pyramidal WSI as Deep Zoom tiles (OpenSeadragon). **CLI:** `wt dzi`.

```python
wt.DziCommand(tile_size=256, overlap=0, jpeg_quality=90, format='jpeg')
cmd(wsi_path: str | None = None, wsi_file: WSIFile | None = None, output_dir='.', name='slide',
    *, on_progress=UNSET, should_cancel=None) -> DziResult
```

`DziResult`: `dzi_path`, `max_level`, `tile_size`, `overlap`, `width`, `height`. Cancellation is checked after every tile.

### PyramidCommand

Convert a WSI to a DZI-optimised tiled pyramidal TIFF (in-process, streaming; openslide + OpenCV + imagecodecs +
tifffile). **CLI:** `wt pyramid`.

```python
wt.PyramidCommand(tile_size=512, quality=85, bigtiff=None, concurrency=4, ome=False)   # concurrency: reader / encoder threads
cmd(wsi_path, output_path, *, on_progress=UNSET, should_cancel=None) -> PyramidResult

wt.read_pyramid_info(path) -> PyramidInfo      # tifffile; bytes / width / height / levels / tile_size
wt.PyramidError                                # VipsError is the same class (old name); wt.vips_available() is always True
```

`PyramidResult`: `PyramidInfo` fields + `path`, `elapsed`. Phase `Building pyramid` (`n` = percent of level 0, `total` = 100).
Output: JPEG tiles (4:2:0 below Q90, shared JPEGTables), one page per 2x level (2x2 mean, floor sizes) down to one tile,
resolution in pixels per inch from the slide's mpp. Written to `.<name>.tmp` then `os.replace`d. `should_cancel` is
checked after every band of `tile_size` rows: the temp file is removed and `Cancelled` raised. `PyramidError` when
the input cannot be opened or read.

`bigtiff=None` picks the container by the slide's size: classic TIFF below 2^31 pixels (width x height), BigTIFF from
there on (`wsi_toolbox.commands.pyramid.auto_bigtiff(width, height)`); `True` / `False` fix it. The pages are the same
in both. A classic TIFF that would reach 4 GB is given up before it is written out: with `None` the pyramid is built
again as BigTIFF (the phase starts over), with `False` `PyramidError` is raised; no temporary file stays behind.

`ImageDescription` of page 0 (ASCII): the provenance as JSON under one key,
`{"wsi_toolbox": {"version", "source", "mpp_x", "mpp_y", "tile_size", "quality"[, "objective_power"][, "vendor"]}}`.
`source` is the input's file name, `mpp_*` are `null` when unknown, `objective_power` (`openslide.objective-power`)
and `vendor` (`openslide.vendor`) are present only when openslide reports them; nothing is derived from the mpp.

`ome=True` (CLI `--ome`): the output is also an OME-TIFF. Page 0's `ImageDescription` is OME-XML instead of the JSON
(`PhysicalSizeX/Y` = mpp, `Objective NominalMagnification` = objective power when known, `TiffData IFD="0"`) and the
lower levels are written twice: as SubIFDs of page 0 (Bio-Formats / QuPath read them as the pyramid) and as the same
top-level pages as without `ome` (openslide and `PyramidalTiffFile` read those; `PyramidInfo.levels` still counts
top-level pages). About a third larger. Name the output `*.ome.tif` so that QuPath prefers Bio-Formats.

## DZI serving

```python
wt.DziLayout(width, height, tile_size=256, overlap=0)   # pure geometry (frozen dataclass)
layout.max_level / layout.level_count / layout.downsample(level)
layout.level_size(level) -> (w, h)       # ceil(W / 2**(max_level - level))
layout.grid(level) -> (cols, rows)
layout.contains(level, col, row) -> bool
layout.tile_rect(level, col, row) -> (x, y, w, h)   # level pixels, overlap included; DziTileNotFound outside
layout.xml(format='jpeg') -> str

wt.DziGenerator(wsi, tile_size=256, overlap=0, format='jpeg')   # wsi: any WSIFile with native levels
gen.layout / gen.max_level / gen.xml()
gen.tile(level, col, row) -> np.ndarray   # RGB uint8 (h, w, 3) == tile_rect size; DziTileNotFound outside
gen.iter_tiles()                          # (level, col, row, tile), full resolution first

wt.encode_tile(tile, format='jpeg', quality=90) -> bytes   # imagecodecs (libjpeg-turbo) / PNG
wt.DziTileNotFound                        # LookupError
```

`PyramidalWSIFile.get_dzi_max_level / get_dzi_level_info / get_dzi_tile / iter_dzi_tiles` and `WSIFile.get_dzi_xml`
are thin wrappers over these. A generator holds only the WSI, so it is as thread-safe as the WSI object
(one per thread).

## Region reads

```python
wt.read_region_at_mpp(wsi, x, y, w, h, target_mpp, *, mpp=None, tile=2048) -> np.ndarray
```

Renders the level-0 box `(x, y, w, h)` (inside the slide) at `target_mpp` µm/px: RGB uint8
`(round(h * mpp / target_mpp), round(w * mpp / target_mpp), 3)` (at least 1 px). `mpp` is level-0 µm/px
(`None` → `wsi.get_mpp()`). The source is the coarsest native level not coarser than the output, with the
same 1 % tolerance as DZI tiles (`wsi_toolbox.region.pick_native_level`); it is resized with Lanczos in
`tile` px squares with a filter margin (no seams; another `tile` changes pixels by at most ±1 of rounding). Outputs finer
than level 0 are upsampled. `ValueError` for a non-positive mpp or an empty box.

## Presets

```python
class TilePreset:                                     # a plain class (was a frozen dataclass); built-ins subclass it
    def __init__(
        self,
        name: str,                                    # stored in {model}/.attrs['preset']
        create_model: Callable[[], torch.nn.Module] | None = None,  # fresh module; not on a device, not .eval()
        norm_mean: tuple[float, float, float] = ImageNet mean,
        norm_std: tuple[float, float, float] = ImageNet std,
        extract_fn: Callable[[model, x], features] | None = None,   # None -> forward_features(x)[:, 0]
        heads: Mapping[str, TileHead] | None = None,  # extra outputs; not with extract_fn
        default_outputs: Iterable[str] = ('cls',),
    )
    name, norm_mean, norm_std, extract_fn, heads, default_outputs   # attributes
    create_model() -> torch.nn.Module                 # subclasses override this method
    output_names: tuple[str, ...]                     # ('cls', 'latent', *heads); ('cls',) with extract_fn
    resolve_outputs(outputs=None, *, with_latent=False) -> tuple[str, ...]   # validate (ValueError) + order
    key_suffix(output: str) -> str                    # '' for cls / latent, the head's key_suffix otherwise
    __call__(model, x) -> Tensor                      # default features (B, D) = first of default_outputs
    outputs(model, x, names) -> dict[str, Tensor]     # selected outputs from ONE forward pass

@dataclass(frozen=True)
class TileHead:
    key_suffix: str                                   # storage key = {model}{key_suffix}
    fn: Callable[[model, tokens], Tensor]             # tokens = forward_features(x) (CLS first) -> (B, D)

get_tile_preset(name: str) -> TilePreset      # registered instance; ValueError lists PRESET_NAMES
PRESET_NAMES: list[str]
# ['uni', 'uni2', 'gigapath', 'gigapath-flash', 'virchow', 'virchow2', 'h-optimus-0',
#  'conch15', 'midnight', 'phikon2', 'hibou-b', 'hibou-l', 'h0-mini', 'phikon', 'kaiko-midnight']
PRESET_ALIASES: dict[str, tuple[str, tuple[str, ...]]]
# {'conch15_768': ('conch15', ('proj',))} — deprecated names; get_tile_preset() warns (DeprecationWarning)
# and returns conch15 with default_outputs=('proj',) and proj stored without the '_768' suffix

# Compatibility tables derived from the presets (aliases included)
create_preset_model(name: str) -> torch.nn.Module      # == get_tile_preset(name).create_model()
PRESET_NORMALIZATION: dict[str, (mean, std)]
PRESET_EXTRACT_FN: dict[str, Callable[[model, x], features]]
# presets whose default features are not forward_features(x)[:, 0]: {'conch15_768', 'kaiko-midnight'}

# Slide-level aggregators
@dataclass(frozen=True)
class SlidePreset:
    module: str                                 # 'titan', 'prism' or 'feather': the module that runs the model
    tile_sources: tuple[tuple[str, str], ...]   # accepted (tile preset, output) pairs
    strict_sources: bool = False                # refuse other sources (FEATHER); the others only warn
    attention: bool = False                     # aggregate_slide_with_attention works (TITAN, FEATHER)
    attention_layers: bool = False              # that attention is per layer (TITAN)

SLIDE_PRESETS: dict[str, SlidePreset]
SLIDE_PRESET_NAMES: list[str]                           # ['titan', 'prism', 'feather-conch15', 'feather-uni', 'feather-uni2']
SLIDE_PRESET_TILE_SOURCES: dict[str, tuple[tuple[str, str], ...]]
# {'titan': (('conch15', 'proj'),), 'prism': (('virchow', 'concat'),), ...} — (tile preset, output) pairs
# (was {'titan': ('conch15_768',)}); groups without an 'output' attr (older files) are read as
# preset='conch15_768' -> ('conch15', 'proj'), anything else -> (preset, 'cls')
create_slide_preset_model(name: str)   # bare model (not on a device, not .eval()); 'prism' -> PerceiverResampler
aggregate_slide(name: str, model, features, coords, patch_size_lv0: int) -> Tensor
# (B, N, D) features, (B, N, 2) coords -> (B, D_slide); PRISM and FEATHER ignore coords / patch_size_lv0
aggregate_slide_with_attention(name: str, model, features, coords, patch_size_lv0: int, layer: int = -1)
# -> (embedding (1, D_slide), {dataset: float32 array}, {attr: int}); B = 1, presets with attention (TITAN, FEATHER).
# Arrays in the order of the features: pool_attention (heads, N) for both; TITAN also self_attention (heads, N) of
# `layer` and the CLS token's own weights self_cls_attention / pool_cls_attention (heads,). Attrs: TITAN layer, num_layers
resolve_attention_layer(layer: int, num_layers: int) -> int   # -1 -> num_layers - 1; ValueError outside the range
check_tile_source(grp: h5py.Group, slide_preset: str)  # ValueError if a strict_sources preset gets another source
resolve_tile_model(hdf5_path: str, slide_preset: str, explicit: str | None = None) -> str
```

PRISM (`wsi_toolbox.presets.slide.prism`) is only its Perceiver resampler, rebuilt in plain torch (the HF remote
code does not load under transformers 5): `PerceiverResampler()(tile_embeddings, tile_mask=None)` returns
`{'image_embedding': (B, 1280), 'image_latents': (B, 512, 1280)}` like `Prism.slide_representations`
(`tile_mask` (B, N) bool is required for B > 1). `create_prism_model()` reads only the `image_resampler.*` tensors of
`model.safetensors`; `load_resampler_state_dict(model, sd)` requires exactly one name per shared tensor (the
checkpoint's layout) and raises on anything missing or extra.

A custom model is a `TilePreset` you construct yourself; see [README.md](README.md#custom-models-tilepreset).

## WSI files

```python
wt.create_wsi_file(path: str, engine: str = 'auto') -> WSIFile    # 'auto' | 'openslide' | 'tifffile' | 'isyntax' | 'standard'
wt.find_wsi_for_h5(h5_path: str) -> str | None                      # xxx.h5 -> xxx.ndpi / .svs / ... in the same dir

wt.WSIFile               # abstract base
wt.PyramidalWSIFile      # base for multi-level files (needed by DziCommand)
wt.OpenSlideFile         # openslide-backed
wt.PyramidalTiffFile     # tifffile-backed (OME-TIFF, pyramid.tif, ...). One instance per thread
wt.ISyntaxFile           # Philips iSyntax (.isyntax / .i2syntax) via pyisyntax / libisyntax. One instance per thread
wt.StandardImage         # plain PNG/JPEG treated as a single-level slide
wt.NativeLevel           # one pyramid level (dimensions, downsample)
```

```python
wsi = wt.create_wsi_file('input.ndpi')
mpp = wsi.get_mpp()
width, height = wsi.get_original_size()
region = wsi.read_region((x, y, w, h))
thumb = wsi.generate_thumbnail(width=1000)
```

## Patch readers

```python
wt.get_patch_reader(h5_path, wsi_path=None, patch_size=256, target_mpp=0.5, white_detector=None, prefetch=1) -> PatchReader
wt.PatchReader          # base: iter_batches(batch_size) -> (batch, coords, desc), get_num_batches(batch_size),
                        #       get_patch_by_coord(coord), patch_count, metadata
wt.CachePatchReader     # reads cache/{patch_size}/ from the HDF5 file
wt.WSIPatchReader       # reads and tiles the WSI on the fly (row strips aligned to native tile rows: align_reads=True)
wt.PrefetchReader       # wraps a reader with a background prefetch queue
```

## Utilities

```python
wt.leiden_cluster(features: np.ndarray, resolution: float = 1.0, n_jobs: int = -1,
                  reporter: Reporter | None = None, seed: int | None = 42) -> np.ndarray
# Leiden (RBConfiguration) on the unweighted kNN graph (k = sqrt(N)) of the PCA components that cover 95% of the
# variance. n_jobs: the KNN search
# phases on the reporter: "PCA" / "KNN" / "Building graph" / "Leiden clustering" / "Finalizing"
wt.reorder_clusters_by_pca(clusters: np.ndarray, pca_values: np.ndarray) -> np.ndarray
wt.rename_namespace(hdf5_path: str, old_namespace: str, new_namespace: str, model: str | None = None)
wt.remove_namespace(hdf5_path: str, namespace: str, model: str | None = None) -> list[str]
```

## Notes

### Dataset writing status

Large datasets (`patches`, `features`, `latent_features`) carry a `writing` attribute (`True` while being
written). See [README.md](README.md#writing-status).

## Complete example

```python
import logging
import threading
import wsi_toolbox as wt

PRESET = 'uni2'      # foundation model
MODEL = 'uni2'       # HDF5 storage key (same as preset by default)

sink = wt.MultiSink(wt.TqdmSink(), wt.LoggingSink(logging.getLogger('pipeline')))
stop = threading.Event()

# 1. Extract
extract_cmd = wt.FeatureExtractionCommand(model=MODEL, preset=PRESET, device='cuda:0', batch_size=256)
extract_result = extract_cmd('output.h5', wsi_path='input.ndpi', on_progress=sink, should_cancel=stop.is_set)
print(f"Features: {extract_result.feature_dim}D")

# 2. UMAP + clustering with one progress stream
pipeline = wt.ClusterWithUmapCommand(
    umap_cmd=wt.UmapCommand(model=MODEL),
    cluster_cmd=wt.ClusteringCommand(model=MODEL, resolution=1.0),
)
result = pipeline('output.h5', on_progress=sink, should_cancel=stop.is_set)
print(f"Clusters: {result.cluster_count}")

# 3. PCA
wt.PCACommand(model=MODEL, n_components=1)('output.h5', on_progress=sink)

# 4. Preview
img = wt.PreviewClustersCommand(model=MODEL, size=64)('output.h5', namespace='default', on_progress=sink)
img.save('preview.jpg')
```
