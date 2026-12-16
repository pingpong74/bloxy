use sgpu::{Extent2D, Offset2D, RasterizationPipeline, RenderArea, RenderingAttachment, RenderingBeginInfo};
use sgpu_taskgraph::{Node, PassImageView, access};
use shaders::post::PresentPushConstants;

use super::{FrameData, Resources};

// using this for future proofing
// probably need this for gamma correct, TAA, etc

pub(super) struct PostConfig {
    pub(super) pipeline: RasterizationPipeline,
}

pub(super) struct PostPass {
    swapchain: PassImageView<access::ColorWrite>,
    output_img: PassImageView<access::FragmentSampledRead>,
    pipeline: RasterizationPipeline,
}

impl Node<Resources, FrameData> for PostPass {
    type Config = PostConfig;

    fn declare(resources: &Resources, config: &Self::Config, write: &mut sgpu_taskgraph::NodeWriter) -> Self {
        Self {
            swapchain: write.default_view(resources.swapchain),
            output_img: write.default_view(resources.output_img),
            pipeline: config.pipeline,
        }
    }

    fn execute(&self, data: &FrameData, context: &mut sgpu_taskgraph::ExecutionContext<'_>) {
        let swapchain = context.view(self.swapchain);
        let output_img = context.sampled_id(self.output_img);

        let extent = Extent2D {
            width: data.width,
            height: data.height,
        };

        context.cmd().begin_rendering(
            &RenderingBeginInfo {
                render_area: RenderArea {
                    offset: Offset2D { x: 0, y: 0 },
                    extent,
                },
                color_attachments: &[
                    RenderingAttachment {
                        image_view: swapchain,
                        load_op: sgpu::LoadOp::DontCare,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            |r| {
                r.bind_rasterization_pipeline(&self.pipeline);
                r.push_constants(&PresentPushConstants {
                    image: output_img,
                });
                r.set_viewport(extent.width, extent.height);
                r.set_scissor(extent.width, extent.height);
                r.draw(3, 1, 0, 0);
            },
        );
    }
}
