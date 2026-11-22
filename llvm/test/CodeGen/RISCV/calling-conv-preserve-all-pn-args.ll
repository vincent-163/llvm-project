; RUN: llc -mtriple=riscv64 -mattr=+m,+a,+f,+d,+c < %s | FileCheck %s

@sink = global [21 x i64] zeroinitializer

define preserve_nonecc void @caller(
    ptr %env, i64 %scratch,
    i64 %s0, i64 %s1, i64 %s2, i64 %s3, i64 %s4, i64 %s5, i64 %s6,
    i64 %s7, i64 %s8, i64 %s9, i64 %s10, i64 %s11, i64 %s12,
    i64 %s13, i64 %s14, i64 %s15, i64 %s16, i64 %s17, i64 %s18) {
entry:
  call preserve_allcc void @publish(
      ptr %env, i64 %scratch,
      i64 %s0, i64 %s1, i64 %s2, i64 %s3, i64 %s4, i64 %s5, i64 %s6,
      i64 %s7, i64 %s8, i64 %s9, i64 %s10, i64 %s11, i64 %s12,
      i64 %s13, i64 %s14, i64 %s15, i64 %s16, i64 %s17, i64 %s18)
  ret void
}

define dso_local preserve_allcc void @publish(
    ptr %env, i64 %scratch,
    i64 %s0, i64 %s1, i64 %s2, i64 %s3, i64 %s4, i64 %s5, i64 %s6,
    i64 %s7, i64 %s8, i64 %s9, i64 %s10, i64 %s11, i64 %s12,
    i64 %s13, i64 %s14, i64 %s15, i64 %s16, i64 %s17, i64 %s18)
    #0 {
entry:
  %env.addr = ptrtoint ptr %env to i64
  store volatile i64 %env.addr, ptr @sink
  %slot1 = getelementptr [21 x i64], ptr @sink, i64 0, i64 1
  store volatile i64 %scratch, ptr %slot1
  %slot2 = getelementptr [21 x i64], ptr @sink, i64 0, i64 2
  store volatile i64 %s0, ptr %slot2
  %slot3 = getelementptr [21 x i64], ptr @sink, i64 0, i64 3
  store volatile i64 %s1, ptr %slot3
  %slot4 = getelementptr [21 x i64], ptr @sink, i64 0, i64 4
  store volatile i64 %s2, ptr %slot4
  %slot5 = getelementptr [21 x i64], ptr @sink, i64 0, i64 5
  store volatile i64 %s3, ptr %slot5
  %slot6 = getelementptr [21 x i64], ptr @sink, i64 0, i64 6
  store volatile i64 %s4, ptr %slot6
  %slot7 = getelementptr [21 x i64], ptr @sink, i64 0, i64 7
  store volatile i64 %s5, ptr %slot7
  %slot8 = getelementptr [21 x i64], ptr @sink, i64 0, i64 8
  store volatile i64 %s6, ptr %slot8
  %slot9 = getelementptr [21 x i64], ptr @sink, i64 0, i64 9
  store volatile i64 %s7, ptr %slot9
  %slot10 = getelementptr [21 x i64], ptr @sink, i64 0, i64 10
  store volatile i64 %s8, ptr %slot10
  %slot11 = getelementptr [21 x i64], ptr @sink, i64 0, i64 11
  store volatile i64 %s9, ptr %slot11
  %slot12 = getelementptr [21 x i64], ptr @sink, i64 0, i64 12
  store volatile i64 %s10, ptr %slot12
  %slot13 = getelementptr [21 x i64], ptr @sink, i64 0, i64 13
  store volatile i64 %s11, ptr %slot13
  %slot14 = getelementptr [21 x i64], ptr @sink, i64 0, i64 14
  store volatile i64 %s12, ptr %slot14
  %slot15 = getelementptr [21 x i64], ptr @sink, i64 0, i64 15
  store volatile i64 %s13, ptr %slot15
  %slot16 = getelementptr [21 x i64], ptr @sink, i64 0, i64 16
  store volatile i64 %s14, ptr %slot16
  %slot17 = getelementptr [21 x i64], ptr @sink, i64 0, i64 17
  store volatile i64 %s15, ptr %slot17
  %slot18 = getelementptr [21 x i64], ptr @sink, i64 0, i64 18
  store volatile i64 %s16, ptr %slot18
  %slot19 = getelementptr [21 x i64], ptr @sink, i64 0, i64 19
  store volatile i64 %s17, ptr %slot19
  %slot20 = getelementptr [21 x i64], ptr @sink, i64 0, i64 20
  store volatile i64 %s18, ptr %slot20
  ret void
}

attributes #0 = { "cogbt.pn.carry.publish" }

; CHECK-LABEL: caller:
; CHECK-NOT: mv
; CHECK: call publish
; CHECK-LABEL: publish:
; CHECK: sd t0,
; CHECK: sd t1,
; CHECK: sd t2,
; CHECK: sd s1,
; CHECK: sd a0,
; CHECK: sd a7,
; CHECK: sd s2,
; CHECK: sd s10,
