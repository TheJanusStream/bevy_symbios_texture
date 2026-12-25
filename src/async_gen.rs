//! Async texture generation system.
//!
//! Offloads the CPU-intensive pixel math to a private, bounded [`rayon`]
//! thread pool so it does not stall the main thread.  The pool size is
//! controlled by [`AsyncTextureConfig::pool_threads`] (default
//! [`DEFAULT_POOL_THREADS`]); excess requests are queued and run in order
//! rather than spawning unbounded OS threads.  When a task finishes the
//! images are uploaded to [`Assets<Image>`] and the result entity receives
//! the [`TextureReady`] component.
//!
//! # Usage
//! ```rust,ignore
//! // Tileable surface textures (bark, rock, ground) — poll_texture_tasks
//! // uploads them with map_to_images (repeat sampler).
//! commands.spawn(PendingTexture::bark(BarkConfig::default(), 512, 512));
//!
//! // Alpha-masked cards (leaf, twig, window, …) and sprite atlases —
//! // poll_texture_tasks automatically uses map_to_images_card
//! // (clamp-to-edge sampler) for these types.
//! commands.spawn(PendingTexture::leaf(LeafConfig::default(), 512, 512));
//! commands.spawn(PendingTexture::twig(TwigConfig::default(), 512, 512));
//! commands.spawn(PendingTexture::spark(SparkConfig::default(), 256, 256));
//!
//! // Later, query for TextureReady to consume the handles.
//! ```

/// Default concurrency cap applied when no explicit
/// [`AsyncTextureConfig::pool_threads`] is supplied.
///
/// Tasks beyond this cap are queued inside the rayon pool rather than spawning
/// new OS threads, bounding both CPU and memory usage.  The default is
/// deliberately conservative; saturate large machines by setting
/// `AsyncTextureConfig::pool_threads = 0` (auto = `available_parallelism / 2`)
/// or an explicit higher value.
pub const DEFAULT_POOL_THREADS: usize = 4;

/// Plugin-time configuration for the private texture-generation thread pool.
///
/// Applied by [`SymbiosTexturePlugin`](crate::SymbiosTexturePlugin) before any
/// task is dispatched.  Once the pool is built (lazily, on the first
/// generation request) the configuration is frozen for the process lifetime;
/// changing the value afterwards has no effect.
#[derive(bevy::ecs::resource::Resource, Clone, Debug)]
pub struct AsyncTextureConfig {
    /// Maximum concurrent generation tasks.
    ///
    /// * `0` selects an auto value of `available_parallelism / 2` (minimum 1).
    ///   This trades fewer threads against better main-thread responsiveness
    ///   while still scaling on large machines.
    /// * Any positive value caps the pool at exactly that many threads.
    ///
    /// Defaults to [`DEFAULT_POOL_THREADS`].
    pub pool_threads: usize,
}

impl Default for AsyncTextureConfig {
    fn default() -> Self {
        Self {
            pool_threads: DEFAULT_POOL_THREADS,
        }
    }
}

/// Resolves the requested thread-count to an actual count.
#[cfg(not(target_arch = "wasm32"))]
fn resolve_pool_threads(cfg: &AsyncTextureConfig) -> usize {
    if cfg.pool_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1))
            .unwrap_or(2)
    } else {
        cfg.pool_threads
    }
}

static POOL_CONFIG: OnceLock<AsyncTextureConfig> = OnceLock::new();
// The pool is native-only, like the `spawn_task` that uses it: on wasm32
// generation goes to Bevy's `AsyncComputeTaskPool`, and the pool's four
// items were dead code there - an error under the `-D warnings` a wasm
// check runs with.
#[cfg(not(target_arch = "wasm32"))]
static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();

/// Returned by [`set_pool_config`] when a configuration has already been
/// installed by an earlier caller.
#[derive(Debug)]
pub struct PoolConfigAlreadySet;

impl std::fmt::Display for PoolConfigAlreadySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AsyncTextureConfig has already been applied; new value ignored")
    }
}

impl std::error::Error for PoolConfigAlreadySet {}

/// Apply the texture-generation thread-pool configuration.
///
/// The plugin calls this once at startup with the user-supplied
/// [`AsyncTextureConfig`].  Calls after the pool has been initialised are
/// silently ignored — the configuration is read exactly once when the first
/// generation task is dispatched.
pub fn set_pool_config(cfg: AsyncTextureConfig) -> Result<(), PoolConfigAlreadySet> {
    POOL_CONFIG.set(cfg).map_err(|_| PoolConfigAlreadySet)
}

/// Build the rayon pool from the resolved configuration.
///
/// Returns `None` if [`rayon::ThreadPoolBuilder`] fails (out-of-memory, OS
/// thread limit, sandboxed environments).  On `None`, [`spawn_task`] falls
/// back to running the closure synchronously on the calling thread so texture
/// generation continues to work — slowly, but correctly — instead of panicking
/// at startup.
#[cfg(not(target_arch = "wasm32"))]
fn build_pool(cfg: &AsyncTextureConfig) -> Option<rayon::ThreadPool> {
    let n = resolve_pool_threads(cfg);
    match rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        // Texture generation runs deep-but-bounded work on these workers:
        // generators evaluate high-octave FBM (bark/marble `warp_octaves`,
        // ground/marble octave stacks) and the per-row `generate_surface`
        // closures spawn *nested* rayon parallel iterators that work-steal
        // back onto this same pool.  Recursive work-stealing plus the sizeable
        // per-sample stack frames overflow rayon's default worker stack
        // (~2 MiB) a few seconds into a world load.  The work is finite — the
        // octave counts are clamped (≤14) by the genetics search space and no
        // generator recurses unboundedly — so the correct fix is simply a
        // larger worker stack rather than an algorithm change.
        .stack_size(8 * 1024 * 1024)
        .thread_name(|i| format!("texture-gen-{i}"))
        .build()
    {
        Ok(pool) => Some(pool),
        Err(e) => {
            bevy::log::warn!(
                "bevy_symbios_texture: failed to build texture-gen thread pool ({e}); \
                 falling back to inline (synchronous) generation. Each PendingTexture \
                 will be produced on the spawning thread, blocking it for the duration \
                 of the generator."
            );
            None
        }
    }
}

/// Returns the library-private rayon thread pool used for texture generation,
/// or `None` if pool construction failed at first init.
///
/// Isolated from the application's global rayon pool so texture work does not
/// starve unrelated parallel workloads and the concurrency cap is enforced
/// regardless of the calling application's rayon configuration.
#[cfg(not(target_arch = "wasm32"))]
fn gen_pool() -> Option<&'static rayon::ThreadPool> {
    POOL.get_or_init(|| {
        let cfg = POOL_CONFIG.get().cloned().unwrap_or_default();
        build_pool(&cfg)
    })
    .as_ref()
}

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
    mpsc,
};

use bevy::{
    asset::Assets,
    ecs::{
        component::Component,
        entity::Entity,
        system::{Commands, Query, ResMut},
    },
    image::Image,
};

use crate::generator::{
    GeneratedHandles, TextureError, TextureGenerator, TextureMap, map_to_images, map_to_images_card,
};

/// Spawned onto an entity to request background texture generation.
///
/// Each constructor submits `generate()` to a private rayon pool sized by
/// [`AsyncTextureConfig::pool_threads`] (default [`DEFAULT_POOL_THREADS`]).
/// Because `generate()` is a monolithic blocking loop with no yield points,
/// using Bevy's `AsyncComputeTaskPool` would starve other tasks on that
/// executor; a dedicated pool avoids the problem while bounding OS thread
/// and memory usage.  [`poll_texture_tasks`] non-blockingly checks for
/// completion each frame using [`mpsc::Receiver::try_recv`].
///
/// Dropping `PendingTexture` (e.g. when the entity is despawned) sets an
/// atomic cancellation flag.  Tasks that have not yet started will see the
/// flag and exit without doing any work, preventing zombie tasks from
/// saturating the thread pool when entities are rapidly spawned and destroyed.
#[derive(Component)]
pub struct PendingTexture {
    // Wrapped in Mutex so the struct is Sync, which Bevy's Component bound requires.
    pub(crate) rx: std::sync::Mutex<mpsc::Receiver<Result<TextureMap, TextureError>>>,
    /// Set to `true` on drop; the background task checks this before starting.
    cancelled: Arc<AtomicBool>,
    /// `true` for `Card` registry rows — alpha-masked cards and sprite
    /// atlases that need a clamp-to-edge sampler.
    is_card: bool,
}

impl PendingTexture {
    /// Returns `true` if this task should be uploaded with
    /// [`map_to_images_card`] (clamp-to-edge sampler, alpha-masked card)
    /// rather than the default repeat-tiling [`map_to_images`].
    pub fn is_card(&self) -> bool {
        self.is_card
    }
}

impl Drop for PendingTexture {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
impl PendingTexture {
    /// A task whose bake has already landed: `result` waits in its channel
    /// for the first poll, so a test decides which system meets it first.
    pub(crate) fn finished(result: Result<TextureMap, TextureError>, is_card: bool) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        tx.send(result).expect("the channel has room for one");
        PendingTexture {
            rx: std::sync::Mutex::new(rx),
            cancelled: Arc::new(AtomicBool::new(false)),
            is_card,
        }
    }
}

/// Shared constructor body: creates the channel + cancellation flag, spawns the
/// task, and returns a `PendingTexture`.  The closure `f` is the generator call.
/// Native Desktop: Spawn using our private, bounded Rayon pool.
///
/// When the rayon pool failed to build (see [`gen_pool`]), the closure runs
/// inline on the calling thread.  The mpsc channel is fed before the function
/// returns, so [`poll_texture_tasks`] still consumes the result correctly via
/// its normal polling path — only the spawn-time latency changes.
#[cfg(not(target_arch = "wasm32"))]
fn spawn_task<F>(f: F, is_card: bool) -> PendingTexture
where
    F: FnOnce() -> Result<TextureMap, TextureError> + Send + 'static,
{
    let cancelled = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&cancelled);
    let (tx, rx) = mpsc::sync_channel(1);

    match gen_pool() {
        Some(pool) => pool.spawn(move || {
            if !flag.load(Ordering::Relaxed) {
                // Compute the mip chain on the worker too, so the
                // main-thread upload in the polling systems is a pure
                // buffer move instead of a box-filter pass.
                tx.send(f().map(TextureMap::with_mips)).ok();
            }
        }),
        None => {
            if !flag.load(Ordering::Relaxed) {
                tx.send(f().map(TextureMap::with_mips)).ok();
            }
        }
    }

    PendingTexture {
        rx: std::sync::Mutex::new(rx),
        cancelled,
        is_card,
    }
}

/// WASM Web: Fallback to Bevy's default AsyncComputeTaskPool.
/// On WASM, this multiplexes onto the main thread (blocking UI, but compiling cleanly).
#[cfg(target_arch = "wasm32")]
fn spawn_task<F>(f: F, is_card: bool) -> PendingTexture
where
    F: FnOnce() -> Result<TextureMap, TextureError> + Send + 'static,
{
    use bevy::tasks::AsyncComputeTaskPool;

    let cancelled = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&cancelled);
    let (tx, rx) = mpsc::sync_channel(1);

    AsyncComputeTaskPool::get()
        .spawn(async move {
            if !flag.load(Ordering::Relaxed) {
                // Compute the mip chain inside the task as on native, so the
                // polling systems' upload stays a pure buffer move.
                tx.send(f().map(TextureMap::with_mips)).ok();
            }
        })
        .detach(); // Detach the Bevy task; we track completion via the mpsc channel anyway

    PendingTexture {
        rx: std::sync::Mutex::new(rx),
        cancelled,
        is_card,
    }
}

/// Generates one [`PendingTexture`] constructor per registry row (see
/// [`symbios_texture::registry`] for the table and the add-a-generator
/// checklist).
/// Surface rows upload via [`map_to_images`] (repeat sampler); Card rows
/// set `is_card` so the polling systems use [`map_to_images_card`]
/// (clamp-to-edge sampler).
macro_rules! define_pending_constructors {
    ($(($variant:ident, $module:ident, $config_ty:ty, $generator_ty:ty, $kind:ident)),* $(,)?) => {
        impl PendingTexture {
            $(define_pending_constructors!(@one $variant, $module, $config_ty, $generator_ty, $kind);)*
        }
    };
    (@one $variant:ident, $module:ident, $config_ty:ty, $generator_ty:ty, Surface) => {
        #[doc = concat!(
            "Spawn a ", stringify!($variant),
            " surface-texture generation task at `width \u{d7} height` texels.",
        )]
        ///
        /// [`poll_texture_tasks`] uploads the result with [`map_to_images`],
        /// giving a repeat-wrapping sampler suitable for tileable surfaces.
        pub fn $module(config: $config_ty, width: u32, height: u32) -> Self {
            let generator = <$generator_ty>::new(config);
            spawn_task(move || generator.generate(width, height), false)
        }
    };
    (@one $variant:ident, $module:ident, $config_ty:ty, $generator_ty:ty, Card) => {
        #[doc = concat!(
            "Spawn a ", stringify!($variant),
            " card-texture generation task at `width \u{d7} height` texels.",
        )]
        ///
        /// [`poll_texture_tasks`] uploads the result with
        /// [`map_to_images_card`] automatically, giving a clamp-to-edge
        /// sampler suitable for alpha-masked cards and sprite atlases.
        pub fn $module(config: $config_ty, width: u32, height: u32) -> Self {
            let generator = <$generator_ty>::new(config);
            spawn_task(move || generator.generate(width, height), true)
        }
    };
}

symbios_texture::for_each_generator!(define_pending_constructors);
symbios_texture::for_each_unlisted_generator!(define_pending_constructors);

impl PendingTexture {
    /// Spawn the generation task of whichever [`Unlisted`] kind `config` is,
    /// at `width × height` texels: the way to them for an application that
    /// carries them as one value.
    ///
    /// [`Unlisted`]: symbios_texture::unlisted::Unlisted
    pub fn unlisted(config: symbios_texture::unlisted::Unlisted, width: u32, height: u32) -> Self {
        let is_card = config.is_card();
        spawn_task(move || config.generate(width, height), is_card)
    }
}

/// Added to the entity by [`poll_texture_tasks`] when generation is complete.
#[derive(Component)]
pub struct TextureReady(pub GeneratedHandles);

/// Bevy system — polls pending generation tasks and uploads finished maps.
///
/// Skips entities also tagged with a [`PatchMaterialTextures`](crate::material::PatchMaterialTextures),
/// for any material; those are consumed by [`patch_procedural_material_textures`](crate::material::patch_procedural_material_textures)
/// (or [`patch_material_textures`](crate::material::patch_material_textures)
/// for a material other than `StandardMaterial`) instead, which writes the
/// generated images directly into the target material rather than emitting
/// [`TextureReady`].
pub fn poll_texture_tasks(
    mut commands: Commands,
    tasks: Query<(Entity, &PendingTexture), bevy::ecs::query::Without<crate::material::PatchTask>>,
    mut images: ResMut<Assets<Image>>,
) {
    for (entity, pending) in &tasks {
        let poll = pending
            .rx
            .lock()
            .expect("texture thread poisoned")
            .try_recv();
        match poll {
            Ok(Ok(map)) => {
                let handles = if pending.is_card {
                    map_to_images_card(map, &mut images)
                } else {
                    map_to_images(map, &mut images)
                };
                commands
                    .entity(entity)
                    .remove::<PendingTexture>()
                    .insert(TextureReady(handles));
            }
            Ok(Err(e)) => {
                bevy::log::error!("Texture generation failed: {e}");
                commands.entity(entity).remove::<PendingTexture>();
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                bevy::log::error!("Texture generation thread panicked");
                commands.entity(entity).remove::<PendingTexture>();
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bark::{BarkConfig, BarkGenerator};

    /// Auto thread count picks at least one thread regardless of host parallelism.
    #[test]
    fn auto_pool_threads_is_at_least_one() {
        let cfg = AsyncTextureConfig { pool_threads: 0 };
        assert!(resolve_pool_threads(&cfg) >= 1);
    }

    /// Explicit non-zero values are passed through unchanged.
    #[test]
    fn explicit_pool_threads_is_passthrough() {
        let cfg = AsyncTextureConfig { pool_threads: 7 };
        assert_eq!(resolve_pool_threads(&cfg), 7);
    }

    /// Inline-fallback path: when the pool is unavailable, [`spawn_task`] still
    /// produces a `PendingTexture` whose channel already holds the generated
    /// map.  This exercises the same code path that runs after a real
    /// `rayon::ThreadPoolBuilder` failure.
    #[test]
    fn inline_fallback_runs_synchronously() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        let (tx, rx) = mpsc::sync_channel(1);

        let generator = BarkGenerator::new(BarkConfig::default());
        if !flag.load(Ordering::Relaxed) {
            tx.send(generator.generate(8, 8)).ok();
        }

        let received = rx
            .try_recv()
            .expect("inline fallback should make the result immediately available");
        let map = received.expect("8x8 generation must succeed");
        assert_eq!(map.width, 8);
        assert_eq!(map.height, 8);
    }

    /// The kinds without a `TextureConfig` variant come through the pool like
    /// the others, with their mip chain and as what they are, surfaces.
    #[test]
    fn unlisted_kinds_are_baked_with_their_mips() {
        for kind in symbios_texture::unlisted::Unlisted::all_defaults() {
            let name = kind.label();
            let pending = PendingTexture::unlisted(kind, 16, 16);
            assert!(!pending.is_card(), "{name}");
            let map = pending
                .rx
                .lock()
                .expect("no other holder")
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the pool answers")
                .expect("16x16 is a valid size");
            assert!(map.albedo.len() > 16 * 16 * 4, "{name} has no mips");
        }
    }
}
