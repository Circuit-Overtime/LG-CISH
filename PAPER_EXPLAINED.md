# LG-CISH: The Paper in Simple Terms

> A plain-language guide to the paper
> **"LG-CISH: Lossless Language-Guided Coverless Image Steganography via CLIP Semantic Hashing and Base-N Positional Coding"**
>
> No maths needed. Technical words are explained when they first appear.

---

## 1. The one-sentence summary

**We hide a secret message by choosing *which* ordinary photos to send and *in what order*, without changing a single pixel, so nothing about the photos looks suspicious and the message can still be read back after the photos are compressed, resized or cropped.**

---

## 2. Background: what problem are we solving?

### Hiding vs. locking

- **Cryptography** *locks* a message. People can see that a secret exists, but they can't read it.
- **Steganography** *hides* a message. People shouldn't even realise a secret exists.

A classic way to picture it is the **"prisoners' problem."** Two prisoners want to plan an escape, but a warden reads every message they pass. The warden lets a message through only if it looks completely normal. So the message doesn't just have to be unreadable. It has to look innocent.

### How people usually hide data in images, and why that breaks

The traditional approach is to **slightly change the pixels** of a photo to store bits:

- **LSB (Least Significant Bit):** change the tiniest part of each pixel's colour value.
- **DCT / DWT (transform methods):** change hidden frequency patterns inside the image.

The changes are invisible to the human eye, but:

1. **Computers can detect them.** Modern detectors (statistical tests and AI models) look at statistics people can't see. LSB images get caught about **97.5%** of the time in our tests.
2. **They are fragile.** If someone compresses the image as a JPEG (as WhatsApp, Instagram and others do), the tiny changes get wiped out and the message is lost.

**The root problem: if you modify the image, you leave traces.**

### The "coverless" idea

**Coverless steganography** takes a different route: **don't modify any image at all.** The secret lives in *which* images you pick, not in their pixels. Existing coverless methods had their own weaknesses, though:

- They used old, hand-designed image fingerprints (such as **perceptual hashes**) that break when an image is cropped or heavily edited.
- They didn't use modern AI models that actually *understand* what's in a picture.

---

## 3. The research goal

We wanted to build a system that:

1. **Hides data without changing any pixels.** The secret is carried only by the *choice and order* of normal photos.
2. **Is lossless.** The receiver gets back **exactly** the original message, with not one bit wrong.
3. **Survives real-world handling.** The message can still be read after JPEG compression, resizing, added noise and cropping.
4. **Can't be detected** by standard detection tools.
5. **Is measured honestly** on capacity, robustness, detectability and how natural the photo sequence looks.

---

## 4. What we built: how LG-CISH works

### The core idea, as an analogy

Imagine you and a friend both own the **same photo album of 40 pictures**, numbered 0 to 39. That album is the **codebook**.

To send a message, you turn it into a list of numbers between 0 and 39 and send the matching photos in order. Your friend looks at each photo, finds which album picture it is, writes down the number, and turns the numbers back into the message.

The photos are real and untouched, so anyone looking sees ordinary pictures.

### Step by step

**On the sender's side:**

1. **Shrink:** the message is compressed (zlib) so it needs fewer photos.
2. **Lock:** it is encrypted with **AES-256**, so even if someone guesses the trick, they can't read it without the key.
3. **Seal:** a **CRC-32** checksum is added. It's like a tamper seal that tells the receiver if anything got corrupted.
4. **Turn into one big number:** all the bytes are treated as a single, very large number.
5. **Write that number in "base 40":** just as we normally write numbers using 10 digits (0 to 9), we write this number using 40 "digits" (0 to 39). Each digit picks one photo from the album.
   - *Tiny example:* the number 1,000,000 in base 40 is the digits **9, 12, 20, 0**, so we send photos #9, #12, #20 and #0.
6. **Send the photos** in that order.

**On the receiver's side:**

1. For each photo received, an AI model called **CLIP** works out which album photo it is (see below).
2. The photo numbers are turned back into the big number, then the seal is checked, the message is decrypted and decompressed.
3. Out comes **the exact original message**.

### Why CLIP is the key ingredient

**CLIP** is an AI model (from OpenAI) that turns any image into a list of numbers describing **what the image means**: "a red boat in a harbour," "a parrot on a branch," and so on. We call this a **semantic fingerprint**.

- Older methods used **perceptual hashes**, fingerprints based on how the pixels *look*. Crop the image and the fingerprint changes completely.
- CLIP's fingerprint is based on **content**. A cropped, blurry or compressed photo of a parrot is still a parrot, so CLIP still recognises which album photo it is.

To make this reliable, we built the album so that **no two photos are too similar** (similarity always kept below 0.85). That way CLIP never confuses one photo for another.

### Why "base-N" coding matters

Each photo picked from 40 options carries about **5.32 bits** of information (log₂ 40). That is the maximum possible for a 40-photo album. A simpler approach that uses only 5 bits per photo wastes space. Base-N coding uses every bit of capacity, which means fewer photos per message.

### Two optional extras to make it look more natural

A long sequence of random, unrelated photos (or the same photo repeating) can look odd to a human. So we added two optional layers. **Neither one changes the hidden message:**

1. **Permutation mode:** guarantees that **no photo repeats** within a group (for example, within every 8 photos). It costs a little capacity (5.19 instead of 5.32 bits per photo) but looks more natural.
2. **AI "alias" photos (the "Language-Guided" part of the name):** each album slot can have several look-alike photos, for example several different pictures of a beach. A vision-capable large language model (LLM) checks that they really show the same thing. All aliases of a slot mean the same number, so the sender can pick whichever one fits the "story" of the sequence best. The receiver decodes it to the same number either way.

---

## 5. How we tested it

- **Images:** 40 photos from three well-known research image collections (**UCID, Kodak, USC-SIPI**), all resized to 512×512.
- **AI model:** CLIP ViT-B/32.
- **Hardware:** an ordinary RTX 3050 laptop GPU.
- **Attacks tested:** 21 kinds of real-world damage: JPEG compression at several quality levels, random noise, "salt and pepper" speckles, shrinking the image, cropping, and converting PNG to WebP.
- **Compared against:** LSB, DCT and DWT–DCT pixel-hiding methods, and a version of our own system that uses perceptual hashing instead of CLIP.

---

## 6. What we found (the results)

| Question | Answer |
|---|---|
| Is the message recovered exactly? | **Yes.** 100% accuracy, zero bit errors on a clean channel, stable over 50 repeated trials. |
| Does it survive damage? | **Yes, in 20 of 21 attacks.** That includes JPEG down to quality 20, heavy noise, shrinking to 25% size and cropping away 40% of the image. It failed only when images were shrunk to **10%** of their size, which is extreme. |
| Can a detector spot it? | **No better than guessing.** Detection was **47.5%** (a coin flip is 50%). LSB was caught **97.5%** of the time. |
| Does the image quality drop? | **Not at all.** The photos are untouched, so quality is perfect (PSNR = ∞, SSIM = 1). |
| Is CLIP really better than old fingerprints? | **Yes, under cropping.** With heavy cropping, CLIP decoded **100%** while perceptual hashing decoded **0%**. A statistical test confirmed this isn't luck (Wilcoxon test, p = 0.0078). |
| How secure is the key? | About **2⁴¹⁵** possible keys (photo ordering combined with the AES-256 key), which is far beyond any brute-force attack. The tamper seal caught **100%** of corrupted messages in 500 tests. |
| Does each piece of the design help? | **Yes.** Without compression, messages need about 182 photos instead of 134. Without base-N coding, about 143. Without CLIP, cropping breaks everything. |

**A worked example:** the sentence *"Meet me at the old harbour at midnight."* became a sequence of **74 ordinary photos** and was decoded back perfectly.

---

## 7. The honest trade-offs (limitations)

Every hiding method trades off three things: **capacity** (how much you can hide), **invisibility** and **robustness**. You can't max out all three.

- **We chose invisibility and robustness, and gave up capacity.**
  - Each photo carries only about **5.3 bits**. A short sentence needs dozens of photos (about 181 photos on average for our test messages).
  - Per pixel, that is roughly 100,000 times less than LSB.
- **Capacity depends on album size.** A bigger album means more bits per photo. Making the album much bigger while keeping photos distinct is future work.
- **The sequence can look odd to a person.** When the album has random unrelated photos, an AI judge rated how natural the sequence looked at only **0.12 out of 1**. With an album built around a single theme, the score rose to **0.88**. Theme matters more than the coding method.
- **"Undetectable" has limits.** We beat the standard pixel-level detector. A smarter adversary who studies *which* photos get sent, or *how often*, might still notice a pattern. Testing against newer AI detectors (SRNet, XuNet) trained specifically on our method is left for future work.
- **Both sides must share the same album** and the same settings in advance.

---

## 8. The conclusion

**LG-CISH shows that you can hide a message in ordinary, untouched photos and get it back perfectly, even after the photos are compressed, resized, noised or cropped, while standard detectors can do no better than guessing.**

The main points:

1. **No pixels changed** means no traces to detect and perfect image quality.
2. **CLIP's content-based fingerprints** make recovery robust, especially against cropping, where older fingerprints fail completely.
3. **Base-N coding** packs in the maximum possible information per photo, and the whole pipeline is **lossless**.
4. The **cost** is low capacity, which is the price of being both invisible and robust. Pixel-based methods can't get those two together.

### Future work

- Grow the album from 40 to **1,000–10,000 photos** to carry more data.
- Use **theme-aware** photo selection so sequences look like real albums.
- Test against **stronger AI detectors** trained specifically on this method.
- Extend the idea to **video and audio**, and try it on real messaging apps.

---

## 9. Quick glossary

| Term | Plain meaning |
|---|---|
| **Steganography** | Hiding the *existence* of a message. |
| **Coverless** | Hiding a message without modifying the carrier (the photos). |
| **Codebook** | The shared album of photos that both sides own. |
| **CLIP** | An AI model that describes what an image *means* as a list of numbers. |
| **Semantic hashing** | Identifying an image by its meaning instead of its exact pixels. |
| **Perceptual hash (pHash)** | An older fingerprint based on how pixels look. It breaks under cropping. |
| **Base-N coding** | Writing a number using N "digits" (here 40), one photo per digit. |
| **Permutation / Lehmer coding** | Another way to turn a number into photos that never repeats a photo within a block. |
| **Aliases** | Look-alike photos that all stand for the same album slot. |
| **AES-256** | Strong, standard encryption. |
| **CRC-32** | A checksum that detects whether data got corrupted. |
| **BER (bit error rate)** | The share of bits that come out wrong. 0 means perfect. |
| **PSNR / SSIM** | Image-quality scores. ∞ and 1 mean "identical to the original." |
| **Steganalysis** | Tools for detecting hidden messages. |
| **Lossless** | You get back *exactly* what you put in. |
