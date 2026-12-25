//! What both networks (`net`: pictures in between, `mask_net`: where the game's UI is) share:
//! buffers, one descriptor layout of storage buffers, compute passes and their submission.

use crate::gpu::{Buffer, Gpu, vkr};
use crate::{Error, Result};
use ash::vk;
use std::sync::Arc;

pub const BINDINGS: usize = 9;

pub struct Pass<P> {
    pub pipe: vk::Pipeline,
    /// one set per parity of the newest frame
    pub sets: [vk::DescriptorSet; 2],
    pub pc: P,
    pub groups: [u32; 3],
}

/// One layer's position in the packed weight buffer, in vec4<u32>
#[derive(Clone, Copy)]
pub struct Layer {
    pub wofs: u32,
    pub bofs: u32,
}

/// Reads one ncnn layer (half-float weights [out][in][k], f32 biases) and appends it packed:
/// per (out/4, in/4, k) a 4x4 matrix, column = input channel.
pub fn pack(src: &mut &[u8], dst: &mut Vec<u32>, ci: usize, co: usize, k: usize) -> Result<Layer> {
    let bad = || Error("the network file is damaged".into());
    let n = ci * co * k;
    let bytes = (n * 2).next_multiple_of(4);
    let total = 4 + bytes + co * 4;
    if src.len() < total || src[..4] != 0x01306B47u32.to_le_bytes() {
        return Err(bad());
    }
    let w = &src[4..4 + bytes];
    let half = |o: usize, i: usize, kk: usize| -> u32 {
        if o >= co || i >= ci {
            return 0;
        }
        let p = ((o * ci + i) * k + kk) * 2;
        u16::from_le_bytes([w[p], w[p + 1]]) as u32
    };
    let wofs = (dst.len() / 4) as u32;
    for o4 in 0..co.div_ceil(4) {
        for i4 in 0..ci.div_ceil(4) {
            for kk in 0..k {
                for j in 0..4 {
                    let h = |c: usize| half(o4 * 4 + c, i4 * 4 + j, kk);
                    dst.push(h(0) | (h(1) << 16));
                    dst.push(h(2) | (h(3) << 16));
                }
            }
        }
    }
    let bofs = (dst.len() / 4) as u32;
    for b in src[4 + bytes..total].chunks_exact(4) {
        dst.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    while !dst.len().is_multiple_of(4) {
        dst.push(0);
    }
    *src = &src[total..];
    Ok(Layer { wofs, bofs })
}

pub struct Kit {
    pub gpu: Arc<Gpu>,
    pub bufs: Vec<Buffer>,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    pipes: Vec<vk::Pipeline>,
    cmd_pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    pub pending: bool,
    /// timestamps around every pass (tests only)
    pub ts: vk::QueryPool,
}

impl Kit {
    /// `pc_bytes`: size of the push constants of every pass
    pub fn new(gpu: Arc<Gpu>, pc_bytes: u32) -> Result<Kit> {
        let mut k = Kit {
            gpu: gpu.clone(),
            bufs: vec![],
            dsl: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pool: vk::DescriptorPool::null(),
            pipes: vec![],
            cmd_pool: vk::CommandPool::null(),
            cb: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            pending: false,
            ts: vk::QueryPool::null(),
        };
        let d = &gpu.device;
        unsafe {
            let b: Vec<_> = (0..BINDINGS as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            k.dsl = vkr(
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b),
                    None,
                ),
                "net set layout",
            )?;
            let ls = [k.dsl];
            let pr = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(pc_bytes)];
            k.layout = vkr(
                d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&ls)
                        .push_constant_ranges(&pr),
                    None,
                ),
                "net pipeline layout",
            )?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(128 * BINDINGS as u32)];
            k.pool = vkr(
                d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(128)
                        .pool_sizes(&sizes),
                    None,
                ),
                "net descriptor pool",
            )?;
            k.cmd_pool = vkr(
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.qf_compute)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                ),
                "net command pool",
            )?;
            k.cb = vkr(
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(k.cmd_pool)
                        .command_buffer_count(1),
                ),
                "net command buffer",
            )?[0];
            k.fence = vkr(
                d.create_fence(&vk::FenceCreateInfo::default(), None),
                "net fence",
            )?;
        }
        Ok(k)
    }

    pub fn buffer(&mut self, bytes: u64, usage: vk::BufferUsageFlags) -> Result<usize> {
        self.bufs
            .push(self.gpu.create_buffer(bytes, usage, false, false)?);
        Ok(self.bufs.len() - 1)
    }

    /// Fills buffer `to` (TRANSFER_DST) and waits for it.
    pub fn upload(&mut self, to: usize, words: &[u32]) -> Result<()> {
        let bytes = words.len() as u64 * 4;
        let tsrc = vk::BufferUsageFlags::TRANSFER_SRC;
        let st = self.gpu.create_buffer(bytes, tsrc, true, false)?;
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, st.ptr, words.len() * 4);
        }
        let copy = [vk::BufferCopy::default().size(bytes)];
        let up =
            self.submit(|d, cb| unsafe { d.cmd_copy_buffer(cb, st.buf, self.bufs[to].buf, &copy) });
        self.pending = up.is_ok();
        let up = up.and_then(|_| self.wait());
        self.gpu.destroy_buffer(&st);
        up
    }

    pub fn pass<P: Copy>(
        &mut self,
        name: &str,
        src: &str,
        binds: &[(u32, usize, usize)],
        pc: P,
        groups: [u32; 3],
    ) -> Result<Pass<P>> {
        let words = crate::shaders::compile_fast(name, src)?;
        let d = &self.gpu.device;
        let m = self.gpu.shader_module(&words)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(m)
            .name(c"main");
        let ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout)];
        let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        unsafe { d.destroy_shader_module(m, None) };
        let pipe = vkr(pipe.map_err(|e| e.1), name)?[0];
        self.pipes.push(pipe);
        let ls = [self.dsl; 2];
        let sets = vkr(
            unsafe {
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&ls),
                )
            },
            "net descriptor sets",
        )?;
        for (par, &set) in sets.iter().enumerate() {
            // bindings a pass does not use point at its first buffer (never read)
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = (0..BINDINGS as u32)
                .map(|b| {
                    let e = binds.iter().find(|x| x.0 == b).unwrap_or(&binds[0]);
                    let i = if par == 0 { e.1 } else { e.2 };
                    [vk::DescriptorBufferInfo::default()
                        .buffer(self.bufs[i].buf)
                        .range(vk::WHOLE_SIZE)]
                })
                .collect();
            let wr: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(b, i)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(b as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(i)
                })
                .collect();
            unsafe { d.update_descriptor_sets(&wr, &[]) };
        }
        Ok(Pass {
            pipe,
            sets: [sets[0], sets[1]],
            pc,
            groups,
        })
    }

    /// records and submits one command buffer on the compute queue
    pub fn submit(&self, rec: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let d = &self.gpu.device;
        unsafe {
            vkr(d.reset_fences(&[self.fence]), "net fence")?;
            vkr(
                d.begin_command_buffer(
                    self.cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ),
                "net begin",
            )?;
            rec(d, self.cb);
            vkr(d.end_command_buffer(self.cb), "net end")?;
            let cbs = [self.cb];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            vkr(
                d.queue_submit(self.gpu.q_compute, &si, self.fence),
                "net submit",
            )
        }
    }

    pub fn barrier(d: &ash::Device, cb: vk::CommandBuffer) {
        let st = vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER
            | vk::PipelineStageFlags::HOST;
        let m = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::HOST_READ,
            )];
        unsafe { d.cmd_pipeline_barrier(cb, st, st, vk::DependencyFlags::empty(), &m, &[], &[]) };
    }

    pub fn run<P: Copy>(&self, cb: vk::CommandBuffer, p: &Pass<P>, par: usize) {
        let d = &self.gpu.device;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[p.sets[par]],
                &[],
            );
            let pc = std::slice::from_raw_parts(&p.pc as *const P as *const u8, size_of::<P>());
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, pc);
            d.cmd_dispatch(cb, p.groups[0], p.groups[1], p.groups[2]);
        }
    }

    pub fn wait(&mut self) -> Result<()> {
        if self.pending {
            // 20 s like the engine's waits: a stuck GPU is an error, not a hang
            let r = unsafe {
                self.gpu
                    .device
                    .wait_for_fences(&[self.fence], true, 20_000_000_000)
            };
            vkr(r, "net wait")?;
            self.pending = false;
        }
        Ok(())
    }
}

impl Drop for Kit {
    fn drop(&mut self) {
        let _ = self.wait();
        let d = &self.gpu.device;
        unsafe {
            for p in &self.pipes {
                d.destroy_pipeline(*p, None);
            }
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.dsl, None);
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_query_pool(self.ts, None);
        }
        for b in &self.bufs {
            self.gpu.destroy_buffer(b);
        }
    }
}
