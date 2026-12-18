---
id: torch13-stream
title: torch_musa 1.3.0 stream interface
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
url: https://github.com/MooreThreads/torch_musa/blob/73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9/torch_musa/csrc/core/MUSAStream.h
revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9
snapshot: evidence/sources/github/torch_musa/csrc/core/MUSAStream.h
sha256: d27f7d1de8a68e2830050fd37cae69d22788a6dc981e9922f501d741abc37a51
line_ranges:
- - 14
  - 17
- - 40
  - 44
- - 153
  - 180
---

Source revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9. Origin: public_documentation.

Lines 14-17:
```text
14: namespace c10 {
15: namespace musa {
16: 
17: using at::musa::kMUSA;
```

Lines 40-44:
```text
40:   }
41: 
42:   operator musaStream_t() const {
43:     return stream();
44:   }
```

Lines 153-180:
```text
153: /**
154:  * Get the default MUSA stream, for the passed MUSA device, or for the
155:  * current device if no device index is passed.  The default stream is
156:  * where most computation occurs when you aren't explicitly using
157:  * streams.
158:  */
159: MUSAStream getDefaultMUSAStream(DeviceIndex device_index = -1);
160: 
161: /**
162:  * Get the current MUSA stream, for the passed MUSA device, or for the
163:  * current device if no device index is passed.  The current MUSA stream
164:  * will usually be the default MUSA stream for the device, but it may
165:  * be different if someone called 'setCurrentMUSAStream' or used 'StreamGuard'
166:  * or 'MUSAStreamGuard'.
167:  */
168: MUSAStream getCurrentMUSAStream(DeviceIndex device_index = -1);
169: 
170: /**
171:  * Set the current stream on the device of the passed in stream to be
172:  * the passed in stream.  Yes, you read that right: this function
173:  * has *nothing* to do with the current device: it toggles the current
174:  * stream of the device of the passed stream.
175:  *
176:  * Confused?  Avoid using this function; prefer using 'MUSAStreamGuard' instead
177:  * (which will switch both your current device and current stream in the way you
178:  * expect, and reset it back to its original state afterwards).
179:  */
180: void setCurrentMUSAStream(MUSAStream stream);
```
