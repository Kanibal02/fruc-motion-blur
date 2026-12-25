//! Vulkan device, queues and resource helpers (raw ash, Vulkan 1.3, VK_NV_optical_flow).

use std::ffi::CStr;

use ash::vk;

use crate::{Error, Result};

pub(crate) fn vkr<T>(r: std::result::Result<T, vk::Result>, what: &str) -> Result<T> {
    r.map_err(|e| Error(format!("{what} failed: {e:?}")))
}

pub(crate) fn vkcheck(r: vk::Result, what: &str) -> Result<()> {
    if r == vk::Result::SUCCESS {
        Ok(())
    } else {
        Err(Error(format!("{what} failed: {r:?}")))
    }
}

/// Owned copy of VkPhysicalDeviceOpticalFlowPropertiesNV plus queried formats.
#[derive(Clone, Debug, Default)]
pub struct OfCaps {
    pub grids: vk::OpticalFlowGridSizeFlagsNV,
    /// hint grid sizes (VkPhysicalDeviceOpticalFlowPropertiesNV::supportedHintGridSizes)
    pub hint_grids: vk::OpticalFlowGridSizeFlagsNV,
    pub hint_supported: bool,
    pub cost_supported: bool,
    pub bidirectional: bool,
    pub global_flow: bool,
    pub min_wh: (u32, u32),
    pub max_wh: (u32, u32),
    pub input_formats: Vec<vk::Format>,
    pub flow_formats: Vec<vk::Format>,
    pub cost_formats: Vec<vk::Format>,
    pub hint_formats: Vec<vk::Format>,
}

pub struct Gpu {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub of: ash::nv::optical_flow::Device,
    pub qf_compute: u32,
    pub qf_flow: u32,
    pub q_compute: vk::Queue,
    pub q_flow: vk::Queue,
    /// second queue of the compute family (round 4: coarse-flow downscale/hint passes, so they
    /// do not queue behind the blur); equals `q_compute` if the family has only one queue
    pub q_aux: vk::Queue,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub caps: OfCaps,
    pub device_name: String,
    pub timestamp_period_ns: f32,
    /// timestamp queries valid on the compute / optical-flow queue
    pub ts_compute: bool,
    pub ts_flow: bool,
}

struct GpuParts {
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    of: ash::nv::optical_flow::Device,
    qf_compute: u32,
    qf_flow: u32,
    q_compute: vk::Queue,
    q_flow: vk::Queue,
    q_aux: vk::Queue,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    caps: OfCaps,
    device_name: String,
    timestamp_period_ns: f32,
    ts_compute: bool,
    ts_flow: bool,
}

impl GpuParts {
    fn into_gpu(self, i0: Instance0) -> Gpu {
        Gpu {
            _entry: i0.entry,
            instance: i0.instance,
            pdev: self.pdev,
            device: self.device,
            of: self.of,
            qf_compute: self.qf_compute,
            qf_flow: self.qf_flow,
            q_compute: self.q_compute,
            q_flow: self.q_flow,
            q_aux: self.q_aux,
            mem_props: self.mem_props,
            caps: self.caps,
            device_name: self.device_name,
            timestamp_period_ns: self.timestamp_period_ns,
            ts_compute: self.ts_compute,
            ts_flow: self.ts_flow,
        }
    }
}

pub struct Buffer {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: u64,
    pub ptr: *mut u8,
}

pub struct Image {
    pub img: vk::Image,
    pub mem: vk::DeviceMemory,
    pub view: vk::ImageView,
    /// optional second view with another (compatible) format, e.g. R16G16_SINT over S10_5 flow
    pub alt_view: vk::ImageView,
    pub width: u32,
    pub height: u32,
}

pub(crate) struct Instance0 {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
}

pub(crate) fn create_instance() -> Result<Instance0> {
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| Error(format!("cannot load the Vulkan loader (vulkan-1.dll): {e}")))?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"fmb-native")
        .api_version(vk::API_VERSION_1_3);
    let ci = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = vkr(
        unsafe { entry.create_instance(&ci, None) },
        "vkCreateInstance",
    )?;
    Ok(Instance0 { entry, instance })
}

pub(crate) fn device_name(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> String {
    let props = unsafe { instance.get_physical_device_properties(pdev) };
    props
        .device_name_as_c_str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub(crate) fn has_extension(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    name: &CStr,
) -> bool {
    let exts = unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
    exts.iter().any(|e| {
        e.extension_name_as_c_str()
            .map(|n| n == name)
            .unwrap_or(false)
    })
}

pub(crate) fn query_of_caps(i0: &Instance0, pdev: vk::PhysicalDevice) -> Result<OfCaps> {
    let mut ofp = vk::PhysicalDeviceOpticalFlowPropertiesNV::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ofp);
    unsafe { i0.instance.get_physical_device_properties2(pdev, &mut p2) };
    let ofi = ash::nv::optical_flow::Instance::new(&i0.entry, &i0.instance);
    let formats = |usage: vk::OpticalFlowUsageFlagsNV| -> Result<Vec<vk::Format>> {
        let info = vk::OpticalFlowImageFormatInfoNV::default().usage(usage);
        let mut count = 0u32;
        let f = ofi.fp().get_physical_device_optical_flow_image_formats_nv;
        vkcheck(
            unsafe { f(pdev, &info, &mut count, std::ptr::null_mut()) },
            "vkGetPhysicalDeviceOpticalFlowImageFormatsNV",
        )?;
        let mut props = vec![vk::OpticalFlowImageFormatPropertiesNV::default(); count as usize];
        if count > 0 {
            let r = unsafe { f(pdev, &info, &mut count, props.as_mut_ptr()) };
            if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                return Err(Error(format!(
                    "vkGetPhysicalDeviceOpticalFlowImageFormatsNV: {r:?}"
                )));
            }
        }
        Ok(props
            .iter()
            .take(count as usize)
            .map(|p| p.format)
            .collect())
    };
    Ok(OfCaps {
        grids: ofp.supported_output_grid_sizes,
        hint_grids: ofp.supported_hint_grid_sizes,
        hint_supported: ofp.hint_supported != 0,
        cost_supported: ofp.cost_supported != 0,
        bidirectional: ofp.bidirectional_flow_supported != 0,
        global_flow: ofp.global_flow_supported != 0,
        min_wh: (ofp.min_width, ofp.min_height),
        max_wh: (ofp.max_width, ofp.max_height),
        input_formats: formats(vk::OpticalFlowUsageFlagsNV::INPUT)?,
        flow_formats: formats(vk::OpticalFlowUsageFlagsNV::OUTPUT)?,
        cost_formats: formats(vk::OpticalFlowUsageFlagsNV::COST)?,
        hint_formats: if ofp.hint_supported != 0 {
            formats(vk::OpticalFlowUsageFlagsNV::HINT)?
        } else {
            vec![]
        },
    })
}

pub(crate) fn pick_queues(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
) -> (Option<u32>, Option<u32>) {
    let fams = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
    let mut compute = None;
    let mut flow = None;
    // prefer a compute family that is not graphics (async compute) only if it also has
    // transfer; otherwise any compute family. Flow: any family with OPTICAL_FLOW_NV.
    for (i, f) in fams.iter().enumerate() {
        if f.queue_flags.contains(vk::QueueFlags::OPTICAL_FLOW_NV) && flow.is_none() {
            flow = Some(i as u32);
        }
        if f.queue_flags.contains(vk::QueueFlags::COMPUTE) && compute.is_none() {
            compute = Some(i as u32);
        }
    }
    (compute, flow)
}

/// Result of checking one physical device for what the engine needs.
pub(crate) struct DeviceCheck {
    pub pdev: vk::PhysicalDevice,
    pub index: usize,
    pub name: String,
    pub discrete: bool,
    /// PCI ids of the maker and the model
    pub ids: (u32, u32),
    /// drawn by the processor (no graphics card)
    pub software: bool,
    pub qf_compute: Option<u32>,
    pub qf_flow: Option<u32>,
    pub caps: Option<OfCaps>,
    /// why the device cannot be used (None = usable)
    pub reject: Option<String>,
}

pub(crate) fn check_device(i0: &Instance0, index: usize, pdev: vk::PhysicalDevice) -> DeviceCheck {
    let props = unsafe { i0.instance.get_physical_device_properties(pdev) };
    let name = device_name(&i0.instance, pdev);
    let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
    let (qc, qf) = pick_queues(&i0.instance, pdev);
    let mut d = DeviceCheck {
        pdev,
        index,
        name,
        discrete,
        ids: (props.vendor_id, props.device_id),
        software: props.device_type == vk::PhysicalDeviceType::CPU,
        qf_compute: qc,
        qf_flow: qf,
        caps: None,
        reject: None,
    };
    if props.api_version < vk::API_VERSION_1_3 {
        d.reject = Some(format!(
            "Vulkan {}.{} < 1.3",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version)
        ));
        return d;
    }
    if !has_extension(&i0.instance, pdev, ash::nv::optical_flow::NAME) {
        d.reject = Some("no VK_NV_optical_flow".into());
        return d;
    }
    if qc.is_none() {
        d.reject = Some("no compute queue family".into());
        return d;
    }
    if qf.is_none() {
        d.reject = Some("no optical-flow queue family".into());
        return d;
    }
    match query_of_caps(i0, pdev) {
        Err(e) => d.reject = Some(format!("optical-flow caps query: {e}")),
        Ok(c) => {
            if !c.input_formats.contains(&vk::Format::R8_UNORM) {
                d.reject = Some("optical flow does not accept R8_UNORM input".into());
            } else if !c.flow_formats.contains(&vk::Format::R16G16_S10_5_NV) {
                d.reject = Some("optical flow does not output R16G16_S10_5_NV".into());
            } else if !c.bidirectional {
                d.reject = Some("no bidirectional optical flow".into());
            }
            d.caps = Some(c);
        }
    }
    d
}

/// Every physical device with what is wrong with it.
pub(crate) fn check_all(i0: &Instance0) -> Result<Vec<DeviceCheck>> {
    let pdevs = vkr(
        unsafe { i0.instance.enumerate_physical_devices() },
        "vkEnumeratePhysicalDevices",
    )?;
    Ok(pdevs
        .iter()
        .enumerate()
        .map(|(i, &p)| check_device(i0, i, p))
        .collect())
}

/// Check every physical device. `want`: an explicit index, or None = the first usable
/// device, discrete GPUs first. Returns (all checks, index into it of the chosen device) or
/// one error listing every device and why it was rejected.
pub(crate) fn select_device(
    i0: &Instance0,
    want: Option<usize>,
) -> Result<(Vec<DeviceCheck>, usize)> {
    let checks = check_all(i0)?;
    let list = || {
        if checks.is_empty() {
            return " (no Vulkan devices found)".to_string();
        }
        checks
            .iter()
            .map(|d| {
                format!(
                    "\n  device {}: {}: {}",
                    d.index,
                    d.name,
                    d.reject.as_deref().unwrap_or("usable")
                )
            })
            .collect::<String>()
    };
    let chosen = match want {
        Some(i) => {
            let Some(d) = checks.get(i) else {
                return Err(Error(format!(
                    "Vulkan device index {i} not found; devices:{}",
                    list()
                )));
            };
            if let Some(r) = &d.reject {
                return Err(Error(format!(
                    "Vulkan device {i} ({}) cannot be used: {r}; devices:{}",
                    d.name,
                    list()
                )));
            }
            i
        }
        None => checks
            .iter()
            .position(|d| d.reject.is_none() && d.discrete)
            .or_else(|| checks.iter().position(|d| d.reject.is_none()))
            .ok_or_else(|| {
                Error(format!(
                    "no Vulkan device supports what fmb-native needs; devices:{}",
                    list()
                ))
            })?,
    };
    Ok((checks, chosen))
}

impl Gpu {
    /// `device_index`: explicit Vulkan physical device, or None = pick the first device that
    /// has VK_NV_optical_flow, an optical-flow queue and the needed formats (discrete first).
    pub fn new(device_index: Option<usize>) -> Result<Gpu> {
        let i0 = create_instance()?;
        // on any failure below the instance (and device, if created) are destroyed
        let r = Self::build(&i0, device_index);
        match r {
            Ok(parts) => Ok(parts.into_gpu(i0)),
            Err(e) => {
                unsafe { i0.instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    fn build(i0: &Instance0, device_index: Option<usize>) -> Result<GpuParts> {
        let (mut checks, chosen) = select_device(i0, device_index)?;
        let d = checks.swap_remove(chosen);
        let pdev = d.pdev;
        let name = d.name;
        let qf_compute = d
            .qf_compute
            .ok_or_else(|| Error("no compute queue family".into()))?;
        let qf_flow = d
            .qf_flow
            .ok_or_else(|| Error("no optical-flow queue family".into()))?;
        let caps = d.caps.ok_or_else(|| Error("no optical-flow caps".into()))?;

        let prio = [1.0f32];
        let prio2 = [1.0f32, 1.0f32];
        let fams0 = unsafe {
            i0.instance
                .get_physical_device_queue_family_properties(pdev)
        };
        let n_compute = fams0
            .get(qf_compute as usize)
            .map(|f| f.queue_count)
            .unwrap_or(1);
        let two = n_compute >= 2;
        let mut qcis = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qf_compute)
                .queue_priorities(if two { &prio2 } else { &prio }),
        ];
        if qf_flow != qf_compute {
            qcis.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(qf_flow)
                    .queue_priorities(&prio),
            );
        }
        let exts = [ash::nv::optical_flow::NAME.as_ptr()];
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .host_query_reset(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let mut fof = vk::PhysicalDeviceOpticalFlowFeaturesNV::default().optical_flow(true);
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut fof);
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qcis)
            .enabled_extension_names(&exts)
            .push_next(&mut f2);
        // nothing after vkCreateDevice can fail, so no device clean-up path is needed here
        let device = vkr(
            unsafe { i0.instance.create_device(pdev, &dci, None) },
            &format!("vkCreateDevice ({name})"),
        )?;
        let of = ash::nv::optical_flow::Device::new(&i0.instance, &device);
        let q_compute = unsafe { device.get_device_queue(qf_compute, 0) };
        let q_flow = unsafe { device.get_device_queue(qf_flow, 0) };
        let q_aux = if two {
            unsafe { device.get_device_queue(qf_compute, 1) }
        } else {
            q_compute
        };
        let mem_props = unsafe { i0.instance.get_physical_device_memory_properties(pdev) };
        let props = unsafe { i0.instance.get_physical_device_properties(pdev) };
        let fams = unsafe {
            i0.instance
                .get_physical_device_queue_family_properties(pdev)
        };
        let ts = |q: u32| {
            fams.get(q as usize)
                .map(|f| f.timestamp_valid_bits > 0)
                .unwrap_or(false)
        };
        Ok(GpuParts {
            pdev,
            device,
            of,
            qf_compute,
            qf_flow,
            q_compute,
            q_flow,
            q_aux,
            mem_props,
            caps,
            device_name: name,
            timestamp_period_ns: props.limits.timestamp_period,
            ts_compute: ts(qf_compute),
            ts_flow: ts(qf_flow),
        })
    }

    pub fn find_mem(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }

    fn alloc(
        &self,
        req: vk::MemoryRequirements,
        host: bool,
        cached: bool,
    ) -> Result<vk::DeviceMemory> {
        let idx = if host {
            let base =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            (if cached {
                self.find_mem(
                    req.memory_type_bits,
                    base | vk::MemoryPropertyFlags::HOST_CACHED,
                )
            } else {
                None
            })
            .or_else(|| self.find_mem(req.memory_type_bits, base))
        } else {
            self.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| self.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
        }
        .ok_or_else(|| Error("no suitable memory type".into()))?;
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(idx);
        vkr(
            unsafe { self.device.allocate_memory(&ai, None) },
            "vkAllocateMemory",
        )
    }

    fn queue_families(&self) -> Vec<u32> {
        if self.qf_compute == self.qf_flow {
            vec![self.qf_compute]
        } else {
            vec![self.qf_compute, self.qf_flow]
        }
    }

    /// `host`: mapped HOST_VISIBLE|HOST_COHERENT (HOST_CACHED preferred if `cached`).
    pub fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
        cached: bool,
    ) -> Result<Buffer> {
        self.create_buffer_ex(size, usage, host, cached, false)
    }

    /// `shared`: CONCURRENT between the compute and optical-flow queue families.
    pub fn create_buffer_ex(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
        cached: bool,
        shared: bool,
    ) -> Result<Buffer> {
        let fams = self.queue_families();
        let mut ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if shared && fams.len() > 1 {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&fams);
        }
        let buf = vkr(
            unsafe { self.device.create_buffer(&ci, None) },
            "vkCreateBuffer",
        )?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
        // on failure free what this call created (VRAM exhaustion is a realistic case)
        let mem = match self.alloc(req, host, cached) {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buf, None) };
                return Err(e);
            }
        };
        let bound = vkr(
            unsafe { self.device.bind_buffer_memory(buf, mem, 0) },
            "vkBindBufferMemory",
        );
        let ptr = bound.and_then(|_| {
            if host {
                vkr(
                    unsafe {
                        self.device
                            .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    },
                    "vkMapMemory",
                )
                .map(|p| p as *mut u8)
            } else {
                Ok(std::ptr::null_mut())
            }
        });
        match ptr {
            Ok(ptr) => Ok(Buffer {
                buf,
                mem,
                size,
                ptr,
            }),
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
                Err(e)
            }
        }
    }

    /// 2D optimal-tiled device-local image with a default view. `of_usage` adds the
    /// VkOpticalFlowImageFormatInfoNV chain; `shared` makes it CONCURRENT between the compute
    /// and optical-flow queue families (no ownership transfers needed).
    #[allow(clippy::too_many_arguments)]
    pub fn create_image(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
        of_usage: Option<vk::OpticalFlowUsageFlagsNV>,
        shared: bool,
        alt_format: Option<vk::Format>,
    ) -> Result<Image> {
        let fams = self.queue_families();
        let mut of_info =
            vk::OpticalFlowImageFormatInfoNV::default().usage(of_usage.unwrap_or_default());
        let mut ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if shared && fams.len() > 1 {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&fams);
        } else {
            ci = ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        if of_usage.is_some() {
            ci = ci.push_next(&mut of_info);
        }
        let img = vkr(
            unsafe { self.device.create_image(&ci, None) },
            &format!("vkCreateImage {format:?} {width}x{height}"),
        )?;
        let req = unsafe { self.device.get_image_memory_requirements(img) };
        // on failure free what this call created (VRAM exhaustion is a realistic case)
        let mem = match self.alloc(req, false, false) {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_image(img, None) };
                return Err(e);
            }
        };
        let mut i = Image {
            img,
            mem,
            view: vk::ImageView::null(),
            alt_view: vk::ImageView::null(),
            width,
            height,
        };
        let r = vkr(
            unsafe { self.device.bind_image_memory(img, mem, 0) },
            "vkBindImageMemory",
        )
        .and_then(|_| {
            i.view = self.create_view(img, format)?;
            if let Some(f) = alt_format {
                i.alt_view = self.create_view(img, f)?;
            }
            Ok(())
        });
        match r {
            Ok(()) => Ok(i),
            Err(e) => {
                self.destroy_image(&i);
                Err(e)
            }
        }
    }

    pub fn create_view(&self, img: vk::Image, format: vk::Format) -> Result<vk::ImageView> {
        let ci = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(color_range());
        vkr(
            unsafe { self.device.create_image_view(&ci, None) },
            &format!("vkCreateImageView {format:?}"),
        )
    }

    pub fn destroy_buffer(&self, b: &Buffer) {
        unsafe {
            if !b.ptr.is_null() {
                self.device.unmap_memory(b.mem);
            }
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    pub fn destroy_image(&self, i: &Image) {
        unsafe {
            if i.alt_view != vk::ImageView::null() {
                self.device.destroy_image_view(i.alt_view, None);
            }
            if i.view != vk::ImageView::null() {
                self.device.destroy_image_view(i.view, None);
            }
            self.device.destroy_image(i.img, None);
            self.device.free_memory(i.mem, None);
        }
    }

    pub fn create_timeline(&self) -> Result<vk::Semaphore> {
        let mut t = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut t);
        vkr(
            unsafe { self.device.create_semaphore(&ci, None) },
            "vkCreateSemaphore(timeline)",
        )
    }

    pub fn wait_timeline(&self, sem: vk::Semaphore, value: u64) -> Result<()> {
        let sems = [sem];
        let vals = [value];
        let wi = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // 20 s: a stuck GPU should surface as an error, not a hang
        vkr(
            unsafe { self.device.wait_semaphores(&wi, 20_000_000_000) },
            "vkWaitSemaphores",
        )
    }

    pub fn shader_module(&self, words: &[u32]) -> Result<vk::ShaderModule> {
        let ci = vk::ShaderModuleCreateInfo::default().code(words);
        vkr(
            unsafe { self.device.create_shader_module(&ci, None) },
            "vkCreateShaderModule",
        )
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub fn image_barrier(
    img: vk::Image,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    old: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(color_range())
}

pub fn grid_bit(grid: u32) -> vk::OpticalFlowGridSizeFlagsNV {
    match grid {
        1 => vk::OpticalFlowGridSizeFlagsNV::TYPE_1X1,
        2 => vk::OpticalFlowGridSizeFlagsNV::TYPE_2X2,
        4 => vk::OpticalFlowGridSizeFlagsNV::TYPE_4X4,
        8 => vk::OpticalFlowGridSizeFlagsNV::TYPE_8X8,
        _ => vk::OpticalFlowGridSizeFlagsNV::UNKNOWN,
    }
}

pub fn grids_list(bits: vk::OpticalFlowGridSizeFlagsNV) -> Vec<u32> {
    [1, 2, 4, 8]
        .into_iter()
        .filter(|&g| bits.contains(grid_bit(g)))
        .collect()
}
