# frozen_string_literal: true

require_relative "../../../lib/elelem/llama/host_memory"

RSpec.describe Elelem::Llama::HostMemory do
  gib = 1024**3

  def detected_on(system) = described_class.detect(Elelem::Llama::Host.new(system:))

  it "picks the reader for the operating system" do
    expect([detected_on("linux-gnu"), detected_on("darwin24"), detected_on("mingw32"), detected_on("freebsd14")])
      .to match([described_class::Linux, described_class::Darwin, described_class::Windows,
                 be_instance_of(described_class)])
  end

  it "does not know the installed memory elsewhere" do
    expect(described_class.new.total).to be_nil
  end

  describe described_class::Linux do
    it "reads the installed memory" do
      memory = described_class.new(read: ->(_) { "MemTotal:       32512992 kB\nMemAvailable:   16777216 kB\n" })

      expect(memory.total).to eq(32_512_992 * 1024)
    end

    it "does not know when /proc is missing" do
      expect(described_class.new(read: ->(path) { raise Errno::ENOENT, path }).total).to be_nil
    end
  end

  describe described_class::Darwin do
    it "reads the installed memory" do
      memory = described_class.new(run: ->(command) { command == "sysctl -n hw.memsize" ? "#{16 * gib}\n" : "" })

      expect(memory.total).to eq(16 * gib)
    end

    it "does not know when sysctl is missing" do
      expect(described_class.new(run: ->(_) { raise Errno::ENOENT }).total).to be_nil
    end
  end

  describe described_class::Windows do
    def status(total:, available:) = [64, 50, total, available, 0, 0, 0, 0, 0].pack("L<L<Q<7")

    it "reads the installed physical memory from the status Windows fills in" do
      memory = described_class.new(global_memory_status: -> { status(total: 32 * gib, available: 16 * gib) })

      expect(memory.total).to eq(32 * gib)
    end

    it "does not know when Windows fills in nothing" do
      expect(described_class.new(global_memory_status: -> {}).total).to be_nil
    end
  end
end
