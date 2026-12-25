//! Bevy asset adapters for the core texture pipeline.
//!
//! The pure trait and data types ([`TextureGenerator`], [`TextureMap`],
//! [`TextureError`], [`Workspace`], [`validate_dimensions`], [`MAX_DIMENSION`])
//! live in the Bevy-free [`symbios_texture::generator`] core module and are
//! re-exported here so the public path `bevy_symbios_texture::generator::*`
//! is unchanged.  This module adds the Bevy-coupled upload helpers that turn
//! a [`TextureMap`] into [`Handle<Image>`] assets.

pub use symbios_texture::generator::{
    MAX_DIMENSION, TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions,
};

use bevy::{
    asset::{Assets, RenderAssetUsages},
    image::{Image, ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    prelude::Handle,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

/// Handles returned after uploading a [`TextureMap`] into Bevy's asset system.
///
/// Cloning is cheap — `Handle<Image>` is a reference-counted asset id.
#[derive(Clone)]
pub struct GeneratedHandles {
    /// Handle to the albedo (colour) image.
    pub albedo: Handle<Image>,
    /// Handle to the tangent-space normal map image.
    pub normal: Handle<Image>,
    /// Handle to the ORM (Occlusion/Roughness/Metallic) image.
    pub roughness: Handle<Image>,
    /// Handle to the emissive (glow) image, when the generator produced one.
    pub emissive: Option<Handle<Image>>,
}

/// Upload a [`TextureMap`] into [`Assets<Image>`] with repeat-wrapping samplers.
///
/// Takes `map` by value to move the pixel buffers directly into the `Image`
/// assets, avoiding an extra copy of up to 3 × W × H × 4 bytes.
///
/// Uploads with [`RenderAssetUsages::RENDER_WORLD`] only, so the CPU pixel
/// buffer is released once the texture reaches the GPU. That is correct for
/// textures bound straight to a material and never sampled back on the CPU, and
/// a meaningful saving on wasm where linear memory never returns to the OS.
/// Callers that read the pixels back after upload (e.g. concatenating layers
/// into a texture array) must use [`map_to_images_with_usages`] with
/// [`RenderAssetUsages::MAIN_WORLD`] to keep `Image::data` resident.
pub fn map_to_images(map: TextureMap, images: &mut Assets<Image>) -> GeneratedHandles {
    map_to_images_with_usages(map, RenderAssetUsages::RENDER_WORLD, images)
}

/// [`map_to_images`] with an explicit [`RenderAssetUsages`] (repeat-wrapping
/// samplers). Pass [`RenderAssetUsages::MAIN_WORLD`] when the resulting
/// `Image::data` must stay CPU-resident after upload; pass
/// [`RenderAssetUsages::RENDER_WORLD`] (what [`map_to_images`] uses) to free it.
pub fn map_to_images_with_usages(
    map: TextureMap,
    usages: RenderAssetUsages,
    images: &mut Assets<Image>,
) -> GeneratedHandles {
    // A chain made on the worker is kept; a base-only map (synchronous
    // callers, FileStore loads) gets the same one here.
    let map = map.with_mips();
    GeneratedHandles {
        albedo: images.add(make_image(
            map.albedo,
            map.width,
            map.height,
            map.mip_level_count,
            TextureFormat::Rgba8UnormSrgb,
            ImageAddressMode::Repeat,
            usages,
        )),
        normal: images.add(make_image(
            map.normal,
            map.width,
            map.height,
            map.mip_level_count,
            TextureFormat::Rgba8Unorm,
            ImageAddressMode::Repeat,
            usages,
        )),
        roughness: images.add(make_image(
            map.roughness,
            map.width,
            map.height,
            map.mip_level_count,
            TextureFormat::Rgba8Unorm,
            ImageAddressMode::Repeat,
            usages,
        )),
        emissive: map.emissive.map(|data| {
            images.add(make_image(
                data,
                map.width,
                map.height,
                map.mip_level_count,
                TextureFormat::Rgba8UnormSrgb,
                ImageAddressMode::Repeat,
                usages,
            ))
        }),
    }
}

/// Upload a [`TextureMap`] into [`Assets<Image>`] with clamp-to-edge samplers.
///
/// Use this for alpha-masked cards (foliage, windows, grilles) and sprite
/// atlases, where the texture must not tile and the alpha
/// silhouette must not bleed across edges.  For tileable surfaces use
/// [`map_to_images`] instead.
///
/// Like [`map_to_images`], uploads with [`RenderAssetUsages::RENDER_WORLD`]
/// only (CPU buffer freed after GPU upload); use
/// [`map_to_images_card_with_usages`] when the pixels must stay CPU-resident.
pub fn map_to_images_card(map: TextureMap, images: &mut Assets<Image>) -> GeneratedHandles {
    map_to_images_card_with_usages(map, RenderAssetUsages::RENDER_WORLD, images)
}

/// [`map_to_images_card`] with an explicit [`RenderAssetUsages`] (clamp-to-edge
/// samplers). See [`map_to_images_with_usages`] for when to choose
/// `MAIN_WORLD` over the default `RENDER_WORLD`.
pub fn map_to_images_card_with_usages(
    map: TextureMap,
    usages: RenderAssetUsages,
    images: &mut Assets<Image>,
) -> GeneratedHandles {
    // A chain made on the worker is kept; a base-only map (synchronous
    // callers, FileStore loads) gets the same one here.
    let map = map.with_mips();
    GeneratedHandles {
        albedo: images.add(make_image(
            map.albedo,
            map.width,
            map.height,
            map.mip_level_count,
            TextureFormat::Rgba8UnormSrgb,
            ImageAddressMode::ClampToEdge,
            usages,
        )),
        normal: images.add(make_image(
            map.normal,
            map.width,
            map.height,
            map.mip_level_count,
            TextureFormat::Rgba8Unorm,
            ImageAddressMode::ClampToEdge,
            usages,
        )),
        roughness: images.add(make_image(
            map.roughness,
            map.width,
            map.height,
            map.mip_level_count,
            TextureFormat::Rgba8Unorm,
            ImageAddressMode::ClampToEdge,
            usages,
        )),
        emissive: map.emissive.map(|data| {
            images.add(make_image(
                data,
                map.width,
                map.height,
                map.mip_level_count,
                TextureFormat::Rgba8UnormSrgb,
                ImageAddressMode::ClampToEdge,
                usages,
            ))
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_image(
    data: Vec<u8>,
    width: u32,
    height: u32,
    mip_level_count: u32,
    format: TextureFormat,
    address_mode: ImageAddressMode,
    usages: RenderAssetUsages,
) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        format,
        usages,
    );
    image.texture_descriptor.mip_level_count = mip_level_count;
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address_mode,
        address_mode_v: address_mode,
        // wgpu requires all filter modes to be Linear when anisotropy_clamp > 1.
        mag_filter: bevy::image::ImageFilterMode::Linear,
        min_filter: bevy::image::ImageFilterMode::Linear,
        mipmap_filter: bevy::image::ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    });
    image
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbios_texture::rock::{RockConfig, RockGenerator};

    #[test]
    fn emissive_maps_chain_and_upload() {
        let mut map = RockGenerator::new(RockConfig::default())
            .generate(8, 8)
            .expect("8x8 generation");
        map.emissive = Some(vec![128u8; map.base_len()]);

        let map = map.with_mips();
        let expected = (64 + 16 + 4 + 1) * 4;
        assert_eq!(
            map.emissive.as_ref().expect("emissive kept").len(),
            expected,
            "with_mips must chain the emissive map too"
        );

        let mut images = Assets::<Image>::default();
        let handles = map_to_images(map, &mut images);
        let handle = handles.emissive.as_ref().expect("emissive handle");
        let img = images.get(handle).expect("emissive image");
        assert_eq!(img.texture_descriptor.mip_level_count, 4);
        assert_eq!(img.texture_descriptor.format, TextureFormat::Rgba8UnormSrgb);
    }

    /// The worker-precomputed chain and the upload-time fallback must
    /// produce byte-identical images.
    #[test]
    fn precomputed_and_on_demand_uploads_are_identical() {
        let generator = RockGenerator::new(RockConfig::default());
        let mut images = Assets::<Image>::default();

        let on_demand = map_to_images(generator.generate(16, 16).expect("gen"), &mut images);
        let precomputed = map_to_images(
            generator.generate(16, 16).expect("gen").with_mips(),
            &mut images,
        );

        for (a, b) in [
            (&on_demand.albedo, &precomputed.albedo),
            (&on_demand.normal, &precomputed.normal),
            (&on_demand.roughness, &precomputed.roughness),
        ] {
            let ia = images.get(a).expect("on-demand image");
            let ib = images.get(b).expect("precomputed image");
            assert_eq!(
                ia.texture_descriptor.mip_level_count,
                ib.texture_descriptor.mip_level_count
            );
            assert_eq!(ia.texture_descriptor.size, ib.texture_descriptor.size);
            assert_eq!(ia.data, ib.data, "upload paths must be byte-identical");
        }
    }
}
