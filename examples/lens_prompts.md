# Lens prompt packs — copy/paste into Train Lens (Contrastive)

Each pack below has matched **positive** and **negative** lists (one prompt per line, equal counts). Drop them into the corresponding fields on the **Train Lens (Contrastive)** node.

**Default settings that work well for FLUX.2 / Qwen-Image:**

- `layer` = `-1` (last layer — pairs with **Steer Conditioning**)
- `steps` = `500`
- `lr` = `0.01`
- `beta` = `50`
- `strength` = `1.0`  *(starting strength; edit models often need 0.5–1.5)*
- `save_name` = `<the lens id below>`

---

## 1. cinematic

Classic test lens. Should produce chiaroscuro, rim light, deep shadows, warm/teal grading.

**positive_texts**
```
a cinematic dramatic portrait with deep shadows and golden rim lighting
a moody chiaroscuro shot with strong directional light from one side
a film-still composition with shallow depth of field and warm color grading
a noir-style frame with high contrast and atmospheric haze
a dramatic cinematic close-up with anamorphic lens flare
a moody scene with low key lighting and rich blacks
a film-grain image with cinematic teal and orange grade
a movie-still framing with strong rim light against a dark background
```

**negative_texts**
```
a flat evenly-lit portrait with no shadows
a snapshot with bright uniform lighting and even exposure
a casual photo with no color grading and clean white balance
a plain product shot with diffuse soft lighting
a clinical bright image with neutral colors
a scene with flat overhead lighting and no contrast
a JPEG with default phone camera processing
a brightly lit composition without rim light or atmosphere
```

---

## 2. vintage_film

Film grain, faded blacks, magenta/cyan colour casts, soft highlight rolloff.

**positive_texts**
```
a vintage 35mm film photograph with visible grain and faded blacks
a 1970s color slide with warm magenta cast and gentle highlight rolloff
a Kodachrome scan with rich saturated reds and deep shadows
an Instamatic snapshot with light leaks and soft focus
a Polaroid SX-70 print with muted contrast and pastel tones
a faded scan of an old film negative with cyan shadows
a grainy film still with halation around bright lights
a worn film print with dust scratches and warm tonal shift
```

**negative_texts**
```
a sharp digital photograph with clean noise-free shadows
a modern phone camera image with high dynamic range
a pristine RAW file with neutral colors and clean blacks
a noise-free studio shot with perfect exposure
a digital portrait with crystal clear detail in shadows
a clean stock photo with neutral white balance
a freshly captured digital image with no grain
a high-resolution mirrorless camera capture with clinical sharpness
```

---

## 3. oil_painting

Brushwork, canvas texture, painterly edges, palette-knife marks. Useful for testing whether the edit instruction survives a strong style shift.

**positive_texts**
```
an oil painting on canvas with visible brushstrokes and impasto texture
a painterly portrait with thick palette-knife marks and rich pigment
a traditional oil-on-canvas study with chunky textured brushwork
an Impressionist-style oil painting with broken color and visible strokes
a Rembrandt-style oil portrait with glazes and warm earth tones
a thickly painted oil painting with canvas weave showing through
a textured oil sketch with bold gestural brushwork
a finished oil painting with layered glazes and pigment buildup
```

**negative_texts**
```
a clean digital photograph with no brushwork or texture
a high-resolution photo with smooth pixel-perfect detail
a sharp photograph with no painterly qualities
a glossy commercial photograph with crisp focus
a digital render with smooth gradients and no texture
a studio photograph with clean even surfaces
a flat scanned document with uniform tone
a photographic portrait with realistic skin texture
```

---

## 4. golden_hour

Colour-grade focused (warm low sun, long shadows, golden highlights) without changing composition. Good test for "does the lens nudge palette without taking over?"

**positive_texts**
```
a golden hour photograph with warm low sun and long soft shadows
a sunset-lit scene with amber light and orange highlights
a late-afternoon image with golden rim light and warm sky
a magic-hour landscape with honey-coloured highlights
a portrait lit by warm setting sun with golden falloff
a backlit subject in warm golden hour light
an image bathed in warm orange evening light
a scene at dusk with rich amber tones and lengthening shadows
```

**negative_texts**
```
a midday photograph with harsh overhead sun and short shadows
a noon scene with cool neutral daylight
a bright midday image with blue-tinted highlights
a scene under flat overcast sky with cool grey tones
an indoor portrait with cool fluorescent lighting
a clinical office photograph with cool white balance
a winter scene with pale cold blue sunlight
a cool-toned afternoon image with neutral white sky
```

---

## 5. ominous

Mood-only lens (no specific aesthetic). Tests whether semantic features transfer: darker palette, lower-key light, tense composition.

**positive_texts**
```
an ominous unsettling scene with looming shadows and tense atmosphere
a dread-filled image with claustrophobic framing and muted colors
a foreboding composition with dark sky and isolating negative space
a tense uneasy frame with low-key lighting and oppressive mood
a sinister image with cold blue shadows and threatening composition
a moody horror still with deep blacks and uncomfortable framing
a haunting image with dim light and decaying environment
a disquieting scene with overcast sky and lonely subject placement
```

**negative_texts**
```
a cheerful bright photograph with warm friendly lighting
an uplifting sunny scene with vibrant happy colors
a welcoming portrait with soft warm light and a smiling subject
a joyful celebratory image with bright pastel colors
a peaceful idyllic landscape with calming light
a wholesome family snapshot with bright daylight
a relaxing beach scene with cheerful blue sky
a positive optimistic frame with golden warm tones
```

---

## Tips

- **Same composition, different concept.** The pairs should differ only on the target concept. Avoid contrasts like "a cinematic portrait" vs "a dog playing fetch" — too many variables.
- **8 pairs is usually enough.** 12 if the concept is subtle.
- **Layer choice matters.** `-1` (last) for **Steer Conditioning**. For **Steer CLIP** at the same layer, use a middle layer (e.g. `num_layers // 2`).
- **Start strength low for edit models.** FLUX.2 [klein] (and other edit models) react strongly to conditioning. Begin at `strength = 0.5`, sweep up.
- **If the lens overrides the edit prompt even at low strength**, retrain at an earlier layer (`-2`, or `num_layers // 2`).
- **Combine after training.** Once a few lenses are saved, **Combine Lenses** lets you stack them: `0.8 × cinematic + 0.5 × golden_hour − 0.3 × vintage_film`.

## A/B test pattern for edits

```
                    ┌─► CLIPTextEncode ─► CONDITIONING ──────────────────┐
Load CLIP ─► CLIP ──┤                                                    ├─► two KSamplers
                    └─► CLIPTextEncode ─► Steer Conditioning ────────────┘   (compare outputs)
                                                ▲
                                          Load Lens
```

Same edit prompt feeds both branches. One sampler outputs vanilla, the other steered. Stack into a 1×2 grid to compare instantly.
