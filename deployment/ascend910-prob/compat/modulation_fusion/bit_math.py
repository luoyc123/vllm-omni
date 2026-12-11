class BitMath:
    def __init__(self, instance, tik):
        self.instance = instance
        self.temporary = instance.Tensor('uint16', (512,), name='bit_temporary', scope=tik.scope_ubuf)
        self.zeros = instance.Tensor('uint16', (512,), name='bit_zeros', scope=tik.scope_ubuf)
        self.ones = instance.Tensor('uint16', (256,), name='bit_ones', scope=tik.scope_ubuf)
        self.high = instance.Tensor('uint16', (256,), name='bit_high', scope=tik.scope_ubuf)
        self.parity = instance.Tensor('int32', (256,), name='bit_parity', scope=tik.scope_ubuf)
        self.rounded = instance.Tensor('int32', (256,), name='bit_rounded', scope=tik.scope_ubuf)
        self.bias = instance.Tensor('int32', (256,), name='bit_bias', scope=tik.scope_ubuf)
        self.magnitude = instance.Tensor('float32', (256,), name='bit_magnitude', scope=tik.scope_ubuf)
        self.finite_bound = instance.Tensor('float32', (256,), name='bit_finite_bound', scope=tik.scope_ubuf)
        instance.vector_dup(128, self.zeros, 0, 4, 1, 8)
        instance.vector_dup(128, self.ones, 1, 2, 1, 8)
        instance.vector_dup(64, self.bias, 32767, 4, 1, 8)
        instance.vector_dup(64, self.finite_bound, 3.4028234663852886e38, 4, 1, 8)

    def expand(self, source, destination):
        instance = self.instance
        instance.vnchwconv(False, False, [self.temporary[32 * index] for index in range(16)],
                          [source[16 * index] for index in range(16)], 1, 0, 0)
        halves = destination.reinterpret_cast_to('uint16')
        instance.vnchwconv(False, False, [halves[32 * index] for index in range(16)],
                          [self.zeros[0] if index % 2 == 0 else self.temporary[32 * (index // 2)]
                           for index in range(16)], 2, 1, 16)

    def pack(self, words, destination):
        instance = self.instance
        halves = words.reinterpret_cast_to('uint16')
        instance.vnchwconv(False, False, [self.temporary[32 * index] for index in range(16)],
                          [halves[32 * index] for index in range(16)], 2, 1, 1)
        instance.vnchwconv(False, False, [destination[16 * index] for index in range(16)],
                          [self.temporary[32 * (2 * (index % 8) + 1) + 16 * (index // 8)]
                           for index in range(16)], 1, 0, 0)

    def round(self, values, destination):
        instance = self.instance
        self.pack(values, self.high)
        instance.vand(128, self.high, self.high, self.ones, 2, 1, 1, 1, 8, 8, 8)
        instance.vnchwconv(False, False, [self.temporary[32 * index] for index in range(16)],
                          [self.high[16 * index] for index in range(16)], 1, 0, 0)
        halves = self.parity.reinterpret_cast_to('uint16')
        instance.vnchwconv(False, False, [halves[32 * index] for index in range(16)],
                          [self.temporary[32 * (index // 2)] if index % 2 == 0 else self.zeros[0]
                           for index in range(16)], 2, 1, 16)
        instance.vadd(64, self.parity, self.parity, self.bias, 4, 1, 1, 1, 8, 8, 8)
        instance.vadd(64, self.rounded, values.reinterpret_cast_to('int32'), self.parity,
                      4, 1, 1, 1, 8, 8, 8)
        instance.vabs(64, self.magnitude, values, 4, 1, 1, 8, 8)
        for section in range(4):
            comparison = instance.vcmp_le(64, self.magnitude[section * 64], self.finite_bound, 1, 1)
            instance.vsel(64, 0, self.rounded.reinterpret_cast_to('float32')[section * 64],
                          comparison, self.rounded.reinterpret_cast_to('float32')[section * 64],
                          values[section * 64], 1, 1, 1, 1, 8, 8, 8)
        self.pack(self.rounded, destination)
