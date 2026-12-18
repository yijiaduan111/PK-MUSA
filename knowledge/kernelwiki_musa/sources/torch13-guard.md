---
id: torch13-guard
title: torch_musa 1.3.0 device and stream guards
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
url: https://github.com/MooreThreads/torch_musa/blob/73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9/torch_musa/csrc/core/MUSAGuard.h
revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9
snapshot: evidence/sources/github/torch_musa/csrc/core/MUSAGuard.h
sha256: ceb5d953710130ff1935a491277ac2c725dc37c0c146e57eec9db8648b6dd046
line_ranges:
- - 9
  - 26
- - 118
  - 158
---

Source revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9. Origin: public_documentation.

Lines 9-26:
```text
9: namespace c10 {
10: namespace musa {
11: using at::musa::kMUSA;
12: using c10::Device;
13: using c10::DeviceType;
14: using c10::optional;
15: using c10::Stream;
16: 
17: struct MUSAGuard {
18:   /// No default constructor.
19:   explicit MUSAGuard() = delete;
20: 
21:   /// Set the current MUSA device to the passed device index.
22:   explicit MUSAGuard(DeviceIndex device_index) : guard_(device_index) {}
23: 
24:   /// Sets the current MUSA device to the passed device.  Errors if the passed
25:   /// device is not a MUSA device.
26:   explicit MUSAGuard(Device device) : guard_(device) {}
```

Lines 118-158:
```text
118: 
119:  private:
120:   c10::impl::InlineOptionalDeviceGuard<impl::MUSAGuardImpl> guard_;
121: };
122: 
123: /// A variant of StreamGuard that is specialized for MUSA.  See MUSAGuard
124: /// for when you can use this.
125: struct MUSAStreamGuard {
126:   /// No default constructor, see Note [Omitted default constructor from RAII]
127:   explicit MUSAStreamGuard() = delete;
128: 
129:   /// Set the current MUSA device to the device associated with the passed
130:   /// stream, and set the current MUSA stream on that device to the passed
131:   /// stream. Errors if the Stream is not a MUSA stream.
132:   explicit MUSAStreamGuard(Stream stream) : guard_(stream) {}
133: 
134:   /// Copy is disallowed
135:   MUSAStreamGuard(const MUSAStreamGuard&) = delete;
136:   MUSAStreamGuard& operator=(const MUSAStreamGuard&) = delete;
137: 
138:   /// Move is disallowed, as MUSAStreamGuard does not have an uninitialized
139:   /// state, which is required for moves on types with nontrivial destructors.
140:   MUSAStreamGuard(MUSAStreamGuard&& other) = delete;
141:   MUSAStreamGuard& operator=(MUSAStreamGuard&& other) = delete;
142: 
143:   /// Resets the currently set stream to the original stream and
144:   /// the currently set device to the original device.  Then,
145:   /// set the current device to the device associated with the passed stream,
146:   /// and set the current stream on that device to the passed stream.
147:   /// Errors if the stream passed is not a MUSA stream.
148:   ///
149:   /// NOTE: this implementation may skip some stream/device setting if
150:   /// it can prove that it is unnecessary.
151:   ///
152:   /// WARNING: reset_stream does NOT preserve previously set streams on
153:   /// different devices.  If you need to set streams on multiple devices
154:   /// on MUSA, use MUSAMultiStreamGuard instead.
155:   void reset_stream(Stream stream) {
156:     guard_.reset_stream(stream);
157:   }
158: 
```
