# frozen_string_literal: true

require_relative "host"

module Elelem
  module Llama
    class HostMemory
      def self.detect(host = Host.new)
        return Linux.new if host.linux?
        return Darwin.new if host.darwin?
        return Windows.new if host.windows?

        new
      end

      def total = nil

      class Linux < HostMemory
        def initialize(read: File.method(:read))
          super()
          @read = read
        end

        def total
          @read.call("/proc/meminfo")[/^MemTotal:\s+(\d+) kB/, 1]&.then { Integer(it) * 1024 }
        rescue SystemCallError
          nil
        end
      end

      class Darwin < HostMemory
        def initialize(run: ->(command) { `#{command}` })
          super()
          @run = run
        end

        def total
          Integer(@run.call("sysctl -n hw.memsize"), exception: false)
        rescue SystemCallError
          nil
        end
      end

      class Windows < HostMemory
        STATUS_SIZE = 64
        TOTAL_PHYSICAL = 8

        KERNEL32 = lambda do
          status = Fiddle::Pointer.malloc(STATUS_SIZE, Fiddle::RUBY_FREE)
          status[0, 4] = [STATUS_SIZE].pack("L")
          filled = Fiddle::Function.new(
            Fiddle.dlopen("kernel32")["GlobalMemoryStatusEx"], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_INT
          ).call(status)

          status[0, STATUS_SIZE] unless filled.zero?
        end

        def initialize(global_memory_status: KERNEL32)
          super()
          @global_memory_status = global_memory_status
        end

        def total = @global_memory_status.call&.unpack1("Q<", offset: TOTAL_PHYSICAL)
      end
    end
  end
end
