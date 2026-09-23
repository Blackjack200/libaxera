#pragma once

// Stock stage configurations for linked pipelines.

#include <axera/frame/format.hpp>
#include <axera/integration/scene.hpp>
#include <axera/ivps/group.hpp>
#include <axera/vdec/types.hpp>

#include <cstdint>

namespace axera::integration {

/// A decoder with one output channel of the stream's own size. `fifo` 0
/// when the channel only feeds a link; `buffers` must exceed the pictures a
/// caller holds, or decoding stalls silently (measured on AX650).
[[nodiscard]] inline vdec::GroupConfig decoder_config(vdec::Payload payload, Size picture, std::uint8_t fifo,
                                                      std::uint32_t buffers = 8,
                                                      vdec::InputMode input = vdec::InputMode::frame) {
    const vdec::Size size{picture.width, picture.height};
    return {
        .payload             = payload,
        .max_picture         = size,
        .stream_buffer_bytes = 1U << 20U,
        .outputs             = {vdec::OutputChannel{
            .output  = {.geometry = vdec::OutputGeometry::original(size), .fifo_depth = fifo},
            .buffers = vdec::FrameBuffers::private_pool(buffers),
        }},
        .input = input,
    };
}

/// An IVPS group scaling its input to `out` NV12 on TDP, rows packed
/// (stride = width; IVE needs that, see ive_decoded_test).
[[nodiscard]] inline ivps::GroupConfig scaler_config(Size out, std::uint8_t fifo, std::uint8_t frames = 4) {
    return {
        .input   = {},
        .outputs = {ivps::OutputChannel{
            .pipe       = {.first = ivps::Filter::tdp({.width  = out.width,
                                                       .height = out.height,
                                                       .stride = out.width,
                                                       .format = PixelFormat::yuv420_semiplanar})},
            .fifo_depth = fifo,
            .pool       = ivps::PoolSource::private_frames(frames),
        }},
        .pool = ivps::PoolSource::private_frames(3),
    };
}

} // namespace axera::integration
