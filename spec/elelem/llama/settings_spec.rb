# frozen_string_literal: true

require_relative "../../../lib/elelem/llama/settings"

RSpec.describe Elelem::Llama::Settings do
  gib = 1024**3
  igpu = { name: "Vulkan0", description: "Intel(R) Iris(R) Xe Graphics", bytes: gib / 2, weights: 0 }

  def settings(**changes)
    described_class.new(n_ctx: 40_960, n_ctx_train: 262_144, kv_cache: "q8_0", threads: 6, overflowing_layers: 0,
                        devices: [], host_bytes: 5 * (1024**3), **changes)
  end

  it "explains a CPU-only load" do
    expect(settings.to_s).to eq(
      "context of 40960 tokens (the model allows 262144), q8_0 KV cache, 6 threads; " \
      "all weights on the CPU; 5.0 GiB of RAM"
    )
  end

  it "says that a GPU without weights still helps with long prompts" do
    expect(settings(devices: [igpu]).to_s).to include(
      "weights on the CPU, Intel(R) Iris(R) Xe Graphics speeds up reading long prompts",
      "5.0 GiB of RAM, 0.5 GiB on Vulkan0"
    )
  end

  it "weighs the weights on the GPU" do
    gpu = { name: "CUDA0", description: "RTX 4090", bytes: 20 * gib, weights: 18 * gib }

    expect(settings(devices: [gpu]).to_s).to include("18.0 GiB of weights on RTX 4090")
  end

  it "mentions expert weights left in RAM" do
    gpu = { name: "CUDA0", description: "", bytes: 10 * gib, weights: 8 * gib }

    expect(settings(devices: [gpu], overflowing_layers: 12).to_s)
      .to include("8.0 GiB of weights on CUDA0; 12 layers keep their expert weights in RAM")
  end
end
