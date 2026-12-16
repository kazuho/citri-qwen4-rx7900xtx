# Build the two-buffer form of a shader. Each address in a direct dispatch is
# a tensor base from push constants plus an offset in words. Layouts are set
# when the graph creates its pipelines. Indirect parameter tables and mixed
# addresses can still use the tag in the actual word index.
require 'open3'

module CitronWorkspaceShader
  OPAQUE = 1 << 16

  # A term is [additive base operands, uncertain operands]. Unclassified
  # integer arithmetic is still usable when all its inputs are private.
  def self.combine(op, values)
    base, uncertain = values.first
    case op
    when 'OpIAdd', 'OpISub'
      rhs, rhs_uncertain = values.fetch(1)
      uncertain |= rhs_uncertain | (op == 'OpIAdd' ? base & rhs : rhs)
      [(base | rhs) & ~uncertain, uncertain]
    when 'OpCopyObject', 'OpBitcast'
      values.first
    when 'OpPhi', 'OpSelect', 'merge'
      common = values.reduce(base) { |mask,(base,_)| mask & base }
      all = values.reduce(0) { |mask,(base,uncertain)| mask | base | uncertain }
      [common, all & ~common]
    else
      [0, values.reduce(0) { |mask,(base,uncertain)| mask | base | uncertain }]
    end
  end

  def self.address_terms(defs, push, arena)
    terms = Hash.new([0,0])
    rules = []
    # Retained function-local arrays and workgroup variables can carry an
    # address through a store/load pair. Merge their possible stored values.
    roots = {}
    root = lambda do |id|
      roots[id] ||= case defs.dig(id,0)
                    when 'OpAccessChain','OpInBoundsAccessChain' then root.call(defs.fetch(id)[2])
                    else id
                    end
    end
    defs.each do |id,(op,type,*args)|
      case op
      when 'OpLoad'
        base = root.call(args.first)
        access = defs[args.first]
        storage = defs.dig(base,2)
        if base == push && access.size == 4 && access.first == 'OpAccessChain'
          field = Integer(defs.fetch(access[3]).fetch(2))
          terms[id] = [1 << field, 0]
        elsif %w[Function Private Workgroup].include?(storage)
          rules << [id,'OpCopyObject',["local#{base}"]]
          terms[id] = nil
        elsif storage == 'StorageBuffer' && base != arena
          struct = defs.dig(defs.dig(base,1),2)
          element = defs.dig(defs.dig(struct,1),1)
          terms[id] = [0,OPAQUE] if defs.dig(element,0) == 'OpTypeStruct'
        elsif !%w[Input StorageBuffer].include?(storage)
          terms[id] = [0,OPAQUE]
        end
        next
      when 'OpFunctionParameter', 'OpFunctionCall', 'OpAtomicLoad'
        terms[id] = [0,OPAQUE]
        next
      when 'OpPhi' then inputs = args.each_slice(2).map(&:first)
      when 'OpSelect' then inputs = args.drop(1)
      else
        next unless %w[OpTypeInt OpTypeFloat OpTypeVector OpTypeStruct OpTypeArray OpTypeMatrix].include?(defs.dig(type,0))
        next if op.start_with?('OpConstant','OpSpecConstant') || op == 'OpUndef'
        inputs = args.select { |arg| arg.start_with?('%') }
        next if inputs.empty?
      end
      rules << [id,op,inputs]
      terms[id] = nil
    end
    [terms,rules,root]
  end

  def self.infer_terms(shader, defs, arena)
    push = defs.find { |_,(op,_,storage)| op == 'OpVariable' && storage == 'PushConstant' }&.first
    terms, rules, root = address_terms(defs, push, arena)
    stores = shader.scan(/^\s*OpStore (%\d+) (%\d+)/).group_by { |ptr,_| root.call(ptr) }
    stores.each do |var, entries|
      next unless %w[Function Private Workgroup].include?(defs.dig(var,2))
      terms["local#{var}"] = nil
      rules << ["local#{var}", 'merge', entries.map(&:last)]
    end
    # Seed loop-carried values from their incoming edges. Joining other
    # predecessors can then only make the inferred set more conservative.
    loop do
      changed = false
      rules.each do |id, op, inputs|
        values = inputs.map { |input| terms[input] }
        next if values.any?(&:nil?) && !%w[OpPhi merge].include?(op)
        values.compact!
        next if values.empty?
        value = combine(op, values)
        next if terms[id] == value
        terms[id] = value
        changed = true
      end
      return terms unless changed
    end
  end

  def self.generate(source, destination)
    shader,status = Open3.capture2('spirv-dis','--raw-id',source)
    abort 'spirv-dis failed' unless status.success?
    defs = shader.scan(/^\s*(%\d+) = (Op\w+)([^\n]*)/).to_h { |id,op,args| [id,[op,*args.split]] }
    uint = defs.key(%w[OpTypeInt 32 0])
    bool = defs.key(['OpTypeBool']) || '%ws_bool'
    arrays = defs.select { |_,v| v == ['OpTypeRuntimeArray',uint] }.keys
    # The writable word array at binding 0. The K/V cache at binding 8 has
    # the same type and stays outside the bank rewrite.
    block = pointer = arena = nil
    defs.each do |id,(op,ary,*rest)|
      next unless op == 'OpTypeStruct' && rest.empty? && arrays.include?(ary) && !shader.match?(/OpMemberDecorate #{id} 0 NonWritable$/)
      ptr = defs.key(['OpTypePointer','StorageBuffer',id])
      var = defs.key(['OpVariable',ptr,'StorageBuffer'])
      next unless var && shader.match?(/OpDecorate #{var} Binding 0$/)
      block, pointer, arena = id, ptr, var
      break
    end
    abort "No word arena in #{source}" unless arena

    definitions = +""
    constants = {}
    literal = lambda do |value|
      constants[value] ||= defs.key(['OpConstant',uint,value.to_s]) || begin
        id = "%ws_c#{value}"
        definitions << "#{id} = OpConstant #{uint} #{value}\n"
        id
      end
    end
    zero, one, two, shift, mask = [0,1,2,30,0x3fff_ffff].map(&literal)
    definitions << "#{bool} = OpTypeBool\n" if bool == '%ws_bool'
    definitions << "%ws_shared = OpSpecConstant #{uint} 0\n%ws_private = OpSpecConstant #{uint} 0\n"
    definitions << "%ws_array = OpTypeArray #{block} #{two}\n%ws_ptr = OpTypePointer StorageBuffer %ws_array\n"
    shader.sub!(/^\s*#{arena} = OpVariable #{pointer} StorageBuffer\n/,"\n")

    terms = infer_terms(shader, defs, arena)
    expressions = {}
    spec = lambda do |type, op, *args|
      expressions[[type,op,*args]] ||= begin
        id = "%ws_s#{expressions.size}"
        definitions << "#{id} = OpSpecConstantOp #{type} #{op} #{args.join(' ')}\n"
        id
      end
    end
    known = spec.call(uint,'BitwiseOr','%ws_private','%ws_shared')
    full_layout = spec.call(bool,'IEqual',known,literal.call(0xffff))
    annotations = +"OpDecorate %ws_shared SpecId 3\nOpDecorate %ws_private SpecId 2\n"
    count = 0
    shader.gsub!(/^(\s*)(%\d+) = Op(?:InBounds)?AccessChain (%\d+) #{arena} (%\d+) (%\d+)$/) do
      indent, id, type, member, index = Regexp.last_match.captures
      count += 1
      bases, uncertain = terms[index] || [0,OPAQUE]
      bank, offset = zero, index
      code = +indent
      if (bases | uncertain) != 0
        annotations << "OpDecorate #{id} NonUniform\n"
        bank, offset = "%ws_bank#{count}", "%ws_offset#{count}"
        code << "#{bank} = OpShiftRightLogical #{uint} #{index} #{shift}\n"
        code << "#{offset} = OpBitwiseAnd #{uint} #{index} #{mask}\n"
        if (uncertain & OPAQUE).zero?
          # A fixed address contains either zero shared bases or a single
          # one. Subtract its constant tag from the affine index so the GPU
          # compiler can fold that adjustment into the base operand.
          selected = spec.call(uint,'BitwiseAnd','%ws_shared',literal.call(bases))
          shared = spec.call(bool,'INotEqual',selected,zero)
          fixed_bank = spec.call(uint,'Select',shared,one,zero)
          tag = spec.call(uint,'ShiftLeftLogical',fixed_bank,shift)
          bad = spec.call(uint,'BitwiseAnd','%ws_shared',literal.call(uncertain))
          if (bases & (bases-1)) != 0
            multiple = spec.call(uint,'BitwiseAnd',selected,spec.call(uint,'ISub',selected,one))
            bad = spec.call(uint,'BitwiseOr',bad,multiple)
          end
          fixed = spec.call(bool,'LogicalAnd',full_layout,spec.call(bool,'IEqual',bad,zero))
          code << "%ws_local#{count} = OpISub #{uint} #{index} #{tag}\n"
          code << "%ws_b#{count} = OpSelect #{uint} #{fixed} #{fixed_bank} #{bank}\n"
          code << "%ws_o#{count} = OpSelect #{uint} #{fixed} %ws_local#{count} #{offset}\n"
          bank, offset = "%ws_b#{count}", "%ws_o#{count}"
        end
      end
      code + "#{id} = OpAccessChain #{type} #{arena} #{bank} #{member} #{offset}"
    end
    abort "No word accesses in #{source}" if count.zero?
    shader.sub!(/^\s*OpCapability Shader$/,"OpCapability Shader\nOpCapability ShaderNonUniform\nOpCapability StorageBufferArrayNonUniformIndexing")
    shader.sub!(/^\s*OpDecorate /){annotations+$&}
    shader.sub!(/^\s*%\d+ = OpFunction /){definitions+"#{arena} = OpVariable %ws_ptr StorageBuffer\n"+$&}
    version = shader[/^; Version: ([\d.]+)/,1]
    IO.popen(['spirv-as','--target-env',"spv#{version}",'-o',destination,'-'],'w') { |io| io.write(shader) }
    abort 'spirv-as failed' unless $?.success?
  end
end

CitronWorkspaceShader.generate(*ARGV) if $PROGRAM_NAME == __FILE__
