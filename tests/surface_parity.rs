//! Byte-parity guard for surface generators ported to the
//! `surface::generate_surface` driver.
//!
//! The golden hashes below were captured from the pre-port (hand-rolled
//! pixel-loop) implementations at 64×64.  The port moves packing into the
//! shared driver without changing any math, so output must stay
//! byte-identical.  If a hash changes on purpose (intentional visual
//! change), re-capture with `cargo test --test surface_parity -- --nocapture`
//! after temporarily printing the new values.

use bevy_symbios_texture::ashlar::{AshlarConfig, AshlarGenerator};
use bevy_symbios_texture::asphalt::{AsphaltConfig, AsphaltGenerator};
use bevy_symbios_texture::bark::{BarkConfig, BarkGenerator};
use bevy_symbios_texture::brick::{BrickConfig, BrickGenerator};
use bevy_symbios_texture::chain_link::{ChainLinkConfig, ChainLinkGenerator};
use bevy_symbios_texture::cobblestone::{CobblestoneConfig, CobblestoneGenerator};
use bevy_symbios_texture::concrete::{ConcreteConfig, ConcreteGenerator};
use bevy_symbios_texture::corrugated::{CorrugatedConfig, CorrugatedGenerator};
use bevy_symbios_texture::encaustic::{EncausticConfig, EncausticGenerator, EncausticPattern};
use bevy_symbios_texture::generator::{TextureGenerator, TextureMap};
use bevy_symbios_texture::ground::{GroundConfig, GroundGenerator};
use bevy_symbios_texture::iron_grille::{IronGrilleConfig, IronGrilleGenerator};
use bevy_symbios_texture::marble::{MarbleConfig, MarbleGenerator};
use bevy_symbios_texture::metal::{MetalConfig, MetalGenerator, MetalStyle};
use bevy_symbios_texture::pavers::{PaversConfig, PaversGenerator, PaversLayout};
use bevy_symbios_texture::plank::{PlankConfig, PlankGenerator};
use bevy_symbios_texture::rock::{RockConfig, RockGenerator};
use bevy_symbios_texture::shingle::{ShingleConfig, ShingleGenerator};
use bevy_symbios_texture::stained_glass::{StainedGlassConfig, StainedGlassGenerator};
use bevy_symbios_texture::stucco::{StuccoConfig, StuccoGenerator};
use bevy_symbios_texture::thatch::{ThatchConfig, ThatchGenerator};
use bevy_symbios_texture::wainscoting::{WainscotingConfig, WainscotingGenerator};
use bevy_symbios_texture::window::{WindowConfig, WindowGenerator};

/// FNV-1a over all three pixel buffers — dependency-free and stable across
/// platforms and Rust versions (unlike `DefaultHasher`).
fn fnv1a(map: &TextureMap) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for buf in [&map.albedo, &map.normal, &map.roughness] {
        for &b in buf.iter() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

fn hash_of(generator: &dyn TextureGenerator) -> u64 {
    fnv1a(&generator.generate(64, 64).expect("64x64 generation"))
}

#[test]
fn rock_output_is_byte_stable() {
    let default_hash = hash_of(&RockGenerator::new(RockConfig::default()));
    let varied_hash = hash_of(&RockGenerator::new(RockConfig {
        seed: 99,
        scale: 5.0,
        attenuation: 1.5,
        ..RockConfig::default()
    }));
    println!("rock: default={default_hash:#018x} varied={varied_hash:#018x}");
    assert_eq!(default_hash, GOLDEN_ROCK_DEFAULT);
    assert_eq!(varied_hash, GOLDEN_ROCK_VARIED);
}

#[test]
fn stucco_output_is_byte_stable() {
    let default_hash = hash_of(&StuccoGenerator::new(StuccoConfig::default()));
    let varied_hash = hash_of(&StuccoGenerator::new(StuccoConfig {
        seed: 5,
        scale: 4.0,
        roughness: 0.7,
        ..StuccoConfig::default()
    }));
    println!("stucco: default={default_hash:#018x} varied={varied_hash:#018x}");
    assert_eq!(default_hash, GOLDEN_STUCCO_DEFAULT);
    assert_eq!(varied_hash, GOLDEN_STUCCO_VARIED);
}

#[test]
fn concrete_output_is_byte_stable() {
    let default_hash = hash_of(&ConcreteGenerator::new(ConcreteConfig::default()));
    let varied_hash = hash_of(&ConcreteGenerator::new(ConcreteConfig {
        seed: 3,
        formwork_lines: 0.0,
        pit_density: 0.3,
        ..ConcreteConfig::default()
    }));
    println!("concrete: default={default_hash:#018x} varied={varied_hash:#018x}");
    assert_eq!(default_hash, GOLDEN_CONCRETE_DEFAULT);
    assert_eq!(varied_hash, GOLDEN_CONCRETE_VARIED);
}

/// One (name, default-hash, varied-hash) parity case per ported generator.
/// Each `case!` row builds the default config and a varied config touching
/// seed plus shape parameters (including enum branches where present).
macro_rules! parity_case {
    ($name:ident, $gen:ident, $default:expr, $varied:expr, $gd:expr, $gv:expr) => {
        #[test]
        fn $name() {
            let default_hash = hash_of(&$gen::new($default));
            let varied_hash = hash_of(&$gen::new($varied));
            println!(
                "{}: default={default_hash:#018x} varied={varied_hash:#018x}",
                stringify!($name)
            );
            assert_eq!(default_hash, $gd, "default config drifted");
            assert_eq!(varied_hash, $gv, "varied config drifted");
        }
    };
}

parity_case!(
    ground_output_is_byte_stable,
    GroundGenerator,
    GroundConfig::default(),
    GroundConfig {
        seed: 99,
        macro_scale: 4.0,
        micro_weight: 0.6,
        ..GroundConfig::default()
    },
    GOLDEN_GROUND_DEFAULT,
    GOLDEN_GROUND_VARIED
);

parity_case!(
    marble_output_is_byte_stable,
    MarbleGenerator,
    MarbleConfig::default(),
    MarbleConfig {
        seed: 9,
        warp_strength: 1.0,
        vein_frequency: 5.0,
        ..MarbleConfig::default()
    },
    GOLDEN_MARBLE_DEFAULT,
    GOLDEN_MARBLE_VARIED
);

parity_case!(
    asphalt_output_is_byte_stable,
    AsphaltGenerator,
    AsphaltConfig::default(),
    AsphaltConfig {
        seed: 4,
        aggregate_density: 0.35,
        stain_level: 0.6,
        ..AsphaltConfig::default()
    },
    GOLDEN_ASPHALT_DEFAULT,
    GOLDEN_ASPHALT_VARIED
);

parity_case!(
    metal_output_is_byte_stable,
    MetalGenerator,
    MetalConfig::default(),
    MetalConfig {
        seed: 8,
        style: MetalStyle::StandingSeam,
        rust_level: 0.5,
        ..MetalConfig::default()
    },
    GOLDEN_METAL_DEFAULT,
    GOLDEN_METAL_VARIED
);

parity_case!(
    corrugated_output_is_byte_stable,
    CorrugatedGenerator,
    CorrugatedConfig::default(),
    CorrugatedConfig {
        seed: 2,
        ridges: 12.0,
        rust_level: 0.6,
        ..CorrugatedConfig::default()
    },
    GOLDEN_CORRUGATED_DEFAULT,
    GOLDEN_CORRUGATED_VARIED
);

parity_case!(
    thatch_output_is_byte_stable,
    ThatchGenerator,
    ThatchConfig::default(),
    ThatchConfig {
        seed: 3,
        density: 18.0,
        layer_count: 12.0,
        ..ThatchConfig::default()
    },
    GOLDEN_THATCH_DEFAULT,
    GOLDEN_THATCH_VARIED
);

parity_case!(
    shingle_output_is_byte_stable,
    ShingleGenerator,
    ShingleConfig::default(),
    ShingleConfig {
        seed: 5,
        shape_profile: 1.0,
        moss_level: 0.5,
        ..ShingleConfig::default()
    },
    GOLDEN_SHINGLE_DEFAULT,
    GOLDEN_SHINGLE_VARIED
);

parity_case!(
    wainscoting_output_is_byte_stable,
    WainscotingGenerator,
    WainscotingConfig::default(),
    WainscotingConfig {
        seed: 6,
        panels_x: 2,
        panels_y: 1,
        ..WainscotingConfig::default()
    },
    GOLDEN_WAINSCOTING_DEFAULT,
    GOLDEN_WAINSCOTING_VARIED
);

parity_case!(
    encaustic_output_is_byte_stable,
    EncausticGenerator,
    EncausticConfig::default(),
    EncausticConfig {
        seed: 7,
        pattern: EncausticPattern::Diamond,
        scale: 3.0,
        ..EncausticConfig::default()
    },
    GOLDEN_ENCAUSTIC_DEFAULT,
    GOLDEN_ENCAUSTIC_VARIED
);

parity_case!(
    pavers_output_is_byte_stable,
    PaversGenerator,
    PaversConfig::default(),
    PaversConfig {
        seed: 11,
        layout: PaversLayout::Hexagonal,
        grout_width: 0.15,
        ..PaversConfig::default()
    },
    GOLDEN_PAVERS_DEFAULT,
    GOLDEN_PAVERS_VARIED
);

parity_case!(
    ashlar_output_is_byte_stable,
    AshlarGenerator,
    AshlarConfig::default(),
    AshlarConfig {
        seed: 12,
        rows: 6,
        cols: 3,
        ..AshlarConfig::default()
    },
    GOLDEN_ASHLAR_DEFAULT,
    GOLDEN_ASHLAR_VARIED
);

parity_case!(
    cobblestone_output_is_byte_stable,
    CobblestoneGenerator,
    CobblestoneConfig::default(),
    CobblestoneConfig {
        seed: 14,
        scale: 9.0,
        roundness: 0.7,
        ..CobblestoneConfig::default()
    },
    GOLDEN_COBBLESTONE_DEFAULT,
    GOLDEN_COBBLESTONE_VARIED
);

parity_case!(
    brick_output_is_byte_stable,
    BrickGenerator,
    BrickConfig::default(),
    BrickConfig {
        seed: 15,
        row_offset: 0.333,
        bevel: 0.2,
        ..BrickConfig::default()
    },
    GOLDEN_BRICK_DEFAULT,
    GOLDEN_BRICK_VARIED
);

parity_case!(
    bark_output_is_byte_stable,
    BarkGenerator,
    BarkConfig::default(),
    BarkConfig {
        seed: 1,
        furrow_multiplier: 0.5,
        ..BarkConfig::default()
    },
    GOLDEN_BARK_DEFAULT,
    GOLDEN_BARK_VARIED
);

parity_case!(
    plank_output_is_byte_stable,
    PlankGenerator,
    PlankConfig::default(),
    PlankConfig {
        seed: 2,
        plank_count: 8.0,
        knot_density: 0.5,
        ..PlankConfig::default()
    },
    GOLDEN_PLANK_DEFAULT,
    GOLDEN_PLANK_VARIED
);

// The four alpha-card generators `symbios-texture` 0.7.0 moved onto the shared
// surface driver (its #19).  Their baselines were captured on 0.6.0, before the
// port, and the port left every one of the eight unmoved — so these rows pin the
// port, not a re-capture of it.  `hash_of` covers albedo, normal and roughness;
// the alpha channel a card also writes is not in the hash.
parity_case!(
    chain_link_output_is_byte_stable,
    ChainLinkGenerator,
    ChainLinkConfig::default(),
    ChainLinkConfig {
        seed: 5,
        cell_count: 12.0,
        wire_radius: 0.1,
        rust_level: 0.6,
        ..ChainLinkConfig::default()
    },
    GOLDEN_CHAIN_LINK_DEFAULT,
    GOLDEN_CHAIN_LINK_VARIED
);

parity_case!(
    iron_grille_output_is_byte_stable,
    IronGrilleGenerator,
    IronGrilleConfig::default(),
    IronGrilleConfig {
        seed: 9,
        bars_x: 6,
        bars_y: 3,
        round_bars: false,
        rust_level: 0.7,
        ..IronGrilleConfig::default()
    },
    GOLDEN_IRON_GRILLE_DEFAULT,
    GOLDEN_IRON_GRILLE_VARIED
);

parity_case!(
    stained_glass_output_is_byte_stable,
    StainedGlassGenerator,
    StainedGlassConfig::default(),
    StainedGlassConfig {
        seed: 4,
        cell_count: 20,
        lead_width: 0.08,
        grime_level: 0.3,
        ..StainedGlassConfig::default()
    },
    GOLDEN_STAINED_GLASS_DEFAULT,
    GOLDEN_STAINED_GLASS_VARIED
);

parity_case!(
    window_output_is_byte_stable,
    WindowGenerator,
    WindowConfig::default(),
    WindowConfig {
        seed: 7,
        panes_x: 3,
        panes_y: 2,
        glass_opacity: 0.55,
        grime_level: 0.4,
        ..WindowConfig::default()
    },
    GOLDEN_WINDOW_DEFAULT,
    GOLDEN_WINDOW_VARIED
);

// Captured from the pre-port implementations (this commit, 64×64).
//
// Re-blessed for `symbios-texture` 0.8.2, all but the chain link, the iron
// grille and the window. It draws eighteen kinds anew, and octaves too fine for
// the picture are left out, which at 64 texels moves the encaustic, metal,
// corrugated and cobblestone rows too. How the redrawn kinds are held to their
// old colour and size is tested there, over settings that are really used.
const GOLDEN_ROCK_DEFAULT: u64 = 0x48a3_8cb1_1f41_a49f;
const GOLDEN_ROCK_VARIED: u64 = 0x1311_090f_4a56_b74b;
const GOLDEN_STUCCO_DEFAULT: u64 = 0x6290_f737_ef6f_879e;
const GOLDEN_STUCCO_VARIED: u64 = 0x02df_321f_6c37_3d7d;
const GOLDEN_CONCRETE_DEFAULT: u64 = 0x51c4_084e_f755_2aea;
const GOLDEN_CONCRETE_VARIED: u64 = 0xf475_da3f_1379_5c00;
const GOLDEN_GROUND_DEFAULT: u64 = 0xa321_db4a_00a3_e2db;
const GOLDEN_GROUND_VARIED: u64 = 0xee9f_8db1_4a42_23f3;
// Re-captured for the 0.6.0 warp_octaves change — see the bark note below.
const GOLDEN_MARBLE_DEFAULT: u64 = 0xfc26_fad0_43da_216f;
const GOLDEN_MARBLE_VARIED: u64 = 0xbe82_345a_2d99_4fad;
const GOLDEN_ASPHALT_DEFAULT: u64 = 0x8fd1_318a_1e12_8b6a;
const GOLDEN_ASPHALT_VARIED: u64 = 0x7cf9_b874_99e4_f89f;
const GOLDEN_METAL_DEFAULT: u64 = 0xae99_2134_2632_3ede;
const GOLDEN_METAL_VARIED: u64 = 0xceb4_b27f_daf7_295d;
const GOLDEN_CORRUGATED_DEFAULT: u64 = 0xfe61_e448_8d22_a997;
const GOLDEN_CORRUGATED_VARIED: u64 = 0x71a5_0167_e438_dab3;
const GOLDEN_THATCH_DEFAULT: u64 = 0x977e_48d4_f0e2_12f4;
const GOLDEN_THATCH_VARIED: u64 = 0x9760_a6b3_7653_ee7a;
const GOLDEN_SHINGLE_DEFAULT: u64 = 0xbdd6_f54e_4851_e5e2;
const GOLDEN_SHINGLE_VARIED: u64 = 0x96ef_48a5_9b99_c135;
const GOLDEN_WAINSCOTING_DEFAULT: u64 = 0xb4e5_fa0d_b1aa_1091;
const GOLDEN_WAINSCOTING_VARIED: u64 = 0x0ebf_594e_8dac_559d;
const GOLDEN_ENCAUSTIC_DEFAULT: u64 = 0x87dc_60d1_e642_0201;
const GOLDEN_ENCAUSTIC_VARIED: u64 = 0x29ac_8c16_45bc_0c2e;
const GOLDEN_PAVERS_DEFAULT: u64 = 0x7469_0a4d_e73a_c2b3;
// Re-blessed for `symbios-texture` 0.7.0.  The varied case is the only
// `Hexagonal` row here, and 0.6.0 fixed two things about that layout: the U
// seam did not tile (its #13 — a flat-top lattice needs an even column count)
// and `hex_sdf`'s `r` is the apothem, not the circumradius, so `hex_cell` drew
// a hexagon that strictly contained its own Voronoi cell and no pixel was ever
// grout (its #17).  `PaversLayout::Square` is untouched, hence the default
// holding.
const GOLDEN_PAVERS_VARIED: u64 = 0x454a_94bd_573f_3d27;
const GOLDEN_ASHLAR_DEFAULT: u64 = 0xba44_5633_2d12_64d6;
const GOLDEN_ASHLAR_VARIED: u64 = 0x8d0b_ad58_0e16_263a;
const GOLDEN_COBBLESTONE_DEFAULT: u64 = 0xa409_4233_28a1_4b02;
const GOLDEN_COBBLESTONE_VARIED: u64 = 0xeb83_5139_2743_f9fc;
// Re-blessed for `symbios-texture` 0.4.3, which wrapped the brick column
// index so a brick straddling the U seam is one colour rather than two. Its
// changelog called the move out and said downstream goldens needed
// re-capturing; this pair was missed, so these two cases had been failing
// since 0.4.3 published — on the untouched tree, at 0.4.4, before any of the
// 0.11 work. Both configs stagger their courses (`BrickConfig::default` has a
// non-zero `row_offset`, and the varied case sets 0.333), which is exactly the
// case the fix moves.
const GOLDEN_BRICK_DEFAULT: u64 = 0x4862_5b55_4672_dff2;
// Re-blessed again for `symbios-texture` 0.7.0: `BrickGenerator::new` now snaps
// `row_offset` to a whole fraction of the scale exactly as the genotype fixup
// already did (its #14), so the varied case's 0.333 at scale 4 becomes 0.25.
// The default's `row_offset` is already snapped, which is why it holds.
const GOLDEN_BRICK_VARIED: u64 = 0x0ce4_62b6_30db_b53c;
// Bark and marble were re-captured after the intentional visual change in
// 0.6.0: warp layers now run `warp_octaves` (default 3) instead of the full
// base `octaves` count (accepted drift, issue #78).
const GOLDEN_BARK_DEFAULT: u64 = 0xeb71_0914_8a56_cf7f;
const GOLDEN_BARK_VARIED: u64 = 0xb040_4b50_bf8f_9223;
// Re-blessed for `symbios-texture` 0.8.0, whose Plank grain runs along its
// boards instead of across them (its #23): the grain FBM's two frequencies
// swapped and the warp moved onto V, sampled on a circle in U.  An intended
// visual change; every other row here held across the same release, which
// also collapsed the generators' private `cell_hash` copies into one.
// (0.7.0 had re-blessed both rows for the rounded joint byte, its #18.)
const GOLDEN_PLANK_DEFAULT: u64 = 0x1fb7_d8ed_9824_121c;
const GOLDEN_PLANK_VARIED: u64 = 0x2deb_af95_7e82_a008;

// Captured on `symbios-texture` 0.6.0 for the four alpha-card generators, and
// unmoved by the 0.7.0 port that put them on the shared surface driver.
const GOLDEN_CHAIN_LINK_DEFAULT: u64 = 0xcf38_9fce_4b5f_f9ad;
const GOLDEN_CHAIN_LINK_VARIED: u64 = 0x6450_202a_9380_34c4;
const GOLDEN_IRON_GRILLE_DEFAULT: u64 = 0x13ae_3556_6bcd_8e76;
const GOLDEN_IRON_GRILLE_VARIED: u64 = 0x108f_6a8e_b810_dd81;
const GOLDEN_STAINED_GLASS_DEFAULT: u64 = 0x80df_7002_1480_c597;
const GOLDEN_STAINED_GLASS_VARIED: u64 = 0xdf93_dfd1_7b18_9623;
const GOLDEN_WINDOW_DEFAULT: u64 = 0x0cdb_aaa8_9459_b670;
const GOLDEN_WINDOW_VARIED: u64 = 0xbb27_9539_7751_c6ba;
