	.text
	.protected	_Z9wmma_tilePK6__halfS1_Pf
	.globl	_Z9wmma_tilePK6__halfS1_Pf
	.p2align	8
	.type	_Z9wmma_tilePK6__halfS1_Pf,@function
_Z9wmma_tilePK6__halfS1_Pf:
		[N-sD---]		INT.BYP.TL p0, SR14.u32, SH22.u32
		[NswD---]	EX	COND.ST.P0 1, 1
		[Nw-D---]		CTRL.BR.ALLPEF BB0_2
		[N--D---]		BIT.LUT.AND R1, SR14, C36
		[N-sD---]		FOP.MOV R2, SH32
		[NswD---]		BIT.LSL.AND R2, SR14, C33, R2
		[NwsD---]		BIT.LUT.OR.AND R2, R2, SR14, C50
		[NswD---]		INT.ADD R3.s32, R2.s32, SH31.s32
		[NwsD---]		INT.BYP R[3:4].s64, R3.s32
		[N-wD---]		BIT.ROT.LSL R5, C45, R3
		[N-sD---]		INT.BYP R[6:7].s64, R2.s32
		[Ns-D---]		BIT.ROT.LSR R3, SH24, R3
		[N-wD---]		BIT.ROT.LSL R8, C45, R6
		[NwsD---]		BIT.LSL.OR R9, R4, C45, R3
		[N-wD---]		FOP.MOV R4, R8
		[N-sD---]		FOP.MOV R8, R5
		[N-sD---]		BIT.ROT.LSR R3, SH24, R6
		[N--D---]		FOP.MOV R10, SH16
		[Ns-D---]		FOP.MOV R11, SH17
		[NswD---]		BIT.LSL.OR R5, R7, C45, R3
		[NwsD---]		INT.BYP I[0:1].s64, R[8:9].s64
		[NswD---]		INT.ADD R[6:7].s64, R[10:11].s64, I[0:1].s64
		[Nw-D--s]		DMA.LD.B32 R14, R[6:7], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[Ns-D--w]		INT.BYP I[0:1].s64, R[4:5].s64
		[Nw-D---]		INT.ADD R[6:7].s64, R[10:11].s64, I[0:1].s64
		[N-sD---]		INT.ADD R2.s32, R2.s32, SH30.s32
		[Nw-D---]		CTRL.NOP
		[NswD---]		FOP.MOV R3, SH23
		[NswD---]		INT.BYP R[15:16].s64, R2.s32
		[Nw-D--s]		DMA.LD.B32 R13, R[6:7], R3, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[NwsD---]		BIT.ROT.LSR R2, SH24, R15
		[N-wD-s-]		DMA.LD.B32 R12, R[6:7], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-wD-ww]		BIT.LSL.OR R16, R16, C45, R2
		[N--D---]		FOP.MOV R6, SH14
		[Ns-D---]		FOP.MOV R7, SH15
		[N--D---]		BIT.ROT.LSL R15, C45, R15
		[Ns-D---]		INT.BYP I[0:1].s64, R[8:9].s64
		[Nw-D---]		INT.ADD R[8:9].s64, R[6:7].s64, I[0:1].s64
		[N-sD---]		INT.BYP I[0:1].s64, R[4:5].s64
		[NswD---]		INT.ADD R[4:5].s64, R[6:7].s64, I[0:1].s64
		[NwsD---]		INT.BYP I[0:1].s64, R[15:16].s64
		[NswD---]		INT.ADD R[6:7].s64, R[6:7].s64, I[0:1].s64
		[Nw-D-s-]		DMA.LD.B32 R19, R[6:7], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-wD-s-]		DMA.LD.B32 R18, R[8:9], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[Nw-Ds--]		DMA.LD.B32 R17, R[4:5], R3, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-sDw--]		INT.BYP I[0:1].s64, R[15:16].s64
		[NswD---]		INT.ADD R[2:3].s64, R[10:11].s64, I[0:1].s64
		[N-wDs--]		DMA.LD.B32 R16, R[4:5], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[Nw-Dwwo]		DMA.LD.B32 R15, R[2:3], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-sD---]		MMA.161616 R2[4:2][2:1].f32, R16[2:2][2:1].f16.row, R12[2:2][2:1].f16.row, 0
		[NwsD---]		FOP.MOV R10, SH29
		[NswD---]		BIT.LSL.AND R10, SR14, C33, R10
		[NwsD---]		BIT.LUT.OR.AND R1, R10, SR14, C59
		[NswD---]		INT.BYP R[10:11].s64, R1.s32
		[NwsD---]		BIT.ROT.LSR R12, SH24, R10
		[N--D---]		BIT.ROT.LSL R10, C45, R10
		[NswD---]		BIT.LSL.OR R11, R11, C45, R12
		[Nw-D---]		FOP.MOV R12, SH18
		[N-sD---]		FOP.MOV R13, SH19
		[N--D---]		INT.ADD R14.s32, R1.s32, SH31.s32
		[NwsD---]		INT.BYP I[0:1].s64, R[10:11].s64
		[N-wD---]		INT.ADD R[10:11].s64, R[12:13].s64, I[0:1].s64
		[Ns-D---]		INT.BYP R[14:15].s64, R14.s32
		[NwsD---]		DMA.ST.B32 R2, R[10:11], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[Nw-D---]		CTRL.NOP
		[NswD---]		BIT.ROT.LSR R2, SH24, R14
		[Ns-D---]		FOP.MOV R16, SH22
		[NwsD---]		BIT.LSL.OR R2, R15, C45, R2
		[NwsD---]		DMA.ST.B32 R3, R[10:11], R16, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[NswD---]		FOP.MOV R3, R2
		[NwsD---]		INT.ADD R2.s32, R1.s32, SH28.s32
		[N--D---]		BIT.ROT.LSL R10, C45, R14
		[NswD---]		INT.BYP R[14:15].s64, R2.s32
		[NwsD---]		FOP.MOV R2, R10
		[N-wD---]		BIT.ROT.LSR R10, SH24, R14
		[Ns-D---]		INT.BYP I[0:1].s64, R[2:3].s64
		[Nw-D---]		INT.ADD R[2:3].s64, R[12:13].s64, I[0:1].s64
		[N-sD---]		BIT.LSL.OR R10, R15, C45, R10
		[NswD---]		DMA.ST.B32 R4, R[2:3], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-wD---]		CTRL.NOP
		[NwsD---]		FOP.MOV R3, R10
		[NwsD---]		INT.ADD R2.s32, R1.s32, SH27.s32
		[N-wD---]		BIT.ROT.LSL R4, C45, R14
		[Ns-D---]		INT.BYP R[10:11].s64, R2.s32
		[NwsD---]		FOP.MOV R2, R4
		[N-wD---]		BIT.ROT.LSR R4, SH24, R10
		[Ns-D---]		INT.BYP I[0:1].s64, R[2:3].s64
		[Nw-D---]		INT.ADD R[2:3].s64, R[12:13].s64, I[0:1].s64
		[N-sD---]		BIT.LSL.OR R4, R11, C45, R4
		[NswD---]		DMA.ST.B32 R5, R[2:3], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-wD---]		CTRL.NOP
		[NwsD---]		BIT.ROT.LSL R2, C45, R10
		[N--D---]		INT.ADD R3.s32, R1.s32, SH26.s32
		[Nw-D---]		FOP.MOV R5, R4
		[NswD---]		FOP.MOV R4, R2
		[Nw-D---]		INT.ADD R2.s32, R1.s32, SH25.s32
		[N-sD---]		INT.BYP I[0:1].s64, R[4:5].s64
		[N-wD---]		INT.ADD R[4:5].s64, R[12:13].s64, I[0:1].s64
		[Ns-D---]		INT.BYP R[10:11].s64, R2.s32
		[NwsD---]		DMA.ST.B32 R6, R[4:5], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[NwsD---]		BIT.ROT.LSR R2, SH24, R10
		[NswD---]		INT.BYP R[3:4].s64, R3.s32
		[N--D---]		BIT.LSL.OR R2, R11, C45, R2
		[N--D---]		BIT.ROT.LSL R5, C45, R10
		[NwsD---]		BIT.ROT.LSR R6, SH24, R3
		[N-wD---]		BIT.LSL.OR R4, R4, C45, R6
		[N--D---]		BIT.ROT.LSL R3, C45, R3
		[N-sD---]		INT.ADD R1.s32, R1.s32, C77.s32
		[NswD---]		INT.BYP R[10:11].s64, R1.s32
		[NwsD---]		BIT.ROT.LSR R1, SH24, R10
		[N-wD---]		BIT.LSL.OR R1, R11, C45, R1
		[N--D---]		BIT.ROT.LSL R6, C45, R10
		[N-sD---]		INT.BYP I[0:1].s64, R[3:4].s64
		[NswD---]		INT.ADD R[3:4].s64, R[12:13].s64, I[0:1].s64
		[NwsD---]		DMA.ST.B32 R7, R[3:4], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-wD---]		FOP.MOV R4, R1
		[N-sD---]		FOP.MOV R1, R5
		[Ns-D---]		FOP.MOV R3, R6
		[NswD---]		INT.BYP I[0:1].s64, R[1:2].s64
		[Nw-D---]		INT.ADD R[1:2].s64, R[12:13].s64, I[0:1].s64
		[N-sD---]		INT.BYP I[0:1].s64, R[3:4].s64
		[NswD---]		INT.ADD R[3:4].s64, R[12:13].s64, I[0:1].s64
		[N-wD---]		DMA.ST.B32 R8, R[1:2], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[NwsD---]		DMA.ST.B32 R9, R[3:4], _, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
BB0_2:
		[N-wD---]		CTRL.NOP
		[N-sD---]	EX	COND.END.ALWAYS 1
		[N-wD---]		CTRL.END
.Lfunc_end0:
	.size	_Z9wmma_tilePK6__halfS1_Pf, .Lfunc_end0-_Z9wmma_tilePK6__halfS1_Pf

	.addrsig
	.mtgpu_metadata.start
---
mtgpu.kernels:
  - .arch_id:        220
    .args:
      - .argBase:
          .address_space:  0
          .align:          8
          .isVolatile:     false
          .layout:         0
          .name:           !str ''
          .offset:         14
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          8
          .isVolatile:     false
          .layout:         0
          .name:           !str ''
          .offset:         16
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          8
          .isVolatile:     false
          .layout:         0
          .name:           !str ''
          .offset:         18
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           Global Spill Base
          .offset:         0
          .reg_bank:       3
          .size:           8
          .type:           18
        .input_mode:     0
        .kind:           19
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           Core Number
          .offset:         2
          .reg_bank:       3
          .size:           4
          .type:           7
        .input_mode:     0
        .kind:           23
    .async_bar_count: 0
    .attr_reg_count: 0
    .attrs:          {}
    .barrier_coef:   4294967295
    .clusterX:       0
    .clusterY:       0
    .clusterZ:       0
    .coef_reg_count: 0
    .const_calc_kernel: !str ''
    .constcalc_attr_reg_count: 0
    .constcalc_temp_reg_count: 0
    .global_atomic_count: 0
    .has_barrier:    false
    .has_cluster_barrier: false
    .has_sqmma_conv: false
    .has_texture:    false
    .imms:
      - .immBase:
          .offset:         20
          .value:          65536
      - .immBase:
          .offset:         21
          .value:          262144
      - .immBase:
          .offset:         22
          .value:          32
      - .immBase:
          .offset:         23
          .value:          16
      - .immBase:
          .offset:         24
          .value:          30
      - .immBase:
          .offset:         25
          .value:          192
      - .immBase:
          .offset:         26
          .value:          136
      - .immBase:
          .offset:         27
          .value:          128
      - .immBase:
          .offset:         28
          .value:          72
      - .immBase:
          .offset:         29
          .value:          4294967280
      - .immBase:
          .offset:         30
          .value:          68
      - .immBase:
          .offset:         31
          .value:          64
      - .immBase:
          .offset:         32
          .value:          4294967288
    .indirect_call_flag: false
    .internal_reg_count: 2
    .local_mem_used_in_cluster: 0
    .max_block_size: 1
    .name:           _Z9wmma_tilePK6__halfS1_Pf
    .private_memory_size: 0
    .shared_atomic_lock_idx: 4294967295
    .shared_memory_size: 20
    .shared_reg_count: 33
    .slot_reg_count: 0
    .temp_reg_count: 20
    .wave_mode:      0
mtgpu.version:
  - 1
  - 0
...

	.mtgpu_metadata.end
