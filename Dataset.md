# Dataset

The **Hierarchical Long Short-Term Memory (H-LSTM)** network was trained on two primary datasets: a **Classical Music Dataset** and a **Contemporary Music Dataset**. These datasets from SymphonyNet were selected to help the model learn distinct musical characteristics and to evaluate its ability to adapt to multiple musical styles as this dataset consists of Polyphonic music files.

---

## Music Representation: Structured Symbolic Format

All music data was converted into a **structured symbolic format**, an event-based representation designed for sequence modeling.

Each musical performance is expressed as a sequence of discrete events:

| **Event Type** | **Description** |
|----------------|-----------------|
| **Note-On** | Key pressed (start of a note) |
| **Note-Off** | Key released (end of a note) |
| **Time-Shift** | Time duration between two consecutive events |
| **Style** | Categorical token defining the genre (e.g., Classical, Contemporary) |
| **Instrument** | Instrument producing the event (e.g., Piano, Violin) |
| **Phrase/Structure** | Marks boundaries or type of macro-level musical phrase |

---

## Data Preprocessing Steps

The raw MIDI files underwent the following transformations:

### **Quantization**
Timing information was quantized to a fixed temporal grid to ensure rhythmic consistency.

### **Conversion to Events**
The quantized MIDI data was translated into the structured event sequence format listed above.

### **Vocabulary Creation**
A distinct vocabulary was created for each event type (Note, Time, Style, etc.), mapping raw values to integer indices compatible with embedding layers.

---

## Classical Music

- **Source:** Compositions from renowned classical composers  
- **Purpose:**  
  To expose the model to complex, multi-part, and long-form structures focusing on melodic and harmonic coherence across extended durations.

---

## Contemporary Music

- **Source:** Jazz standards and improvised performances  
- **Purpose:**  
  To teach the model syncopated rhythms, blue notes, and harmonic progressions characteristic of pop improvisation.

---

## Muspy

Muspy is a python library which has various tools from pre-processing .mid files to post processing by fixing the music. It will handle all the preprocessing operations and provide the Note Events by handling missing and unknown values.

---

## Summary

The success of the H-LSTM in modeling long-term musical coherence is strongly linked to this **event-based representation**, which treats structure, style, and phrase information as explicit conditioning signals throughout the sequence.
