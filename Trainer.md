# Training Process (Trainer.py)

The `Trainer.py` script manages the optimization of the H-LSTM network using standard supervised learning techniques. The training loop relies on **Cross-Entropy Loss** and the **Adam optimizer** to learn the parameters of the hierarchical model.

---

## Loss Function and Optimization

### **Loss Function**
- **Cross-Entropy Loss (PyTorch NLLLoss)**  
  This loss is used for multi-class prediction, where the model selects the next event token from the vocabulary.  
  It measures how well the predicted probability distribution matches the true next event.

### **Optimizer**
- **Adam Optimizer**  
  Combines the strengths of AdaGrad and RMSProp.  
  Efficient, adaptive, and well-suited for sequence modeling tasks.

---

## Training Pipeline

The training loop processes event sequences across epochs and mini-batches.

### **1. Batch Preparation**
- Structured event sequences are grouped into batches.  
- Input sequence **X** is offset by one timestep to form the target sequence **Y**, where:  
  - `Y_t` = the actual next event following `X_t`.

### **2. Forward Pass**
- The batched input is fed through the H-LSTM model.
- Hidden states are:
  - Reinitialized at the start of each batch, or  
  - Carried over (if stateful training is enabled).
- The model outputs a probability distribution over all vocabulary tokens at every timestep.

### **3. Loss Calculation**
- The predicted probability distribution is compared with the true next event (`Y`) using Cross-Entropy Loss.
- This produces a scalar loss value for the batch.

### **4. Backpropagation**
- Gradients of the loss are computed with respect to all model parameters.

### **5. Parameter Update**
- The Adam optimizer updates the weights and biases according to the computed gradients.
- This process iteratively reduces the loss across epochs.

---

## Evaluation and Validation

### **Validation Set**
A separate validation split is used after each epoch to measure generalization on unseen data.

### **Metrics**
- **Perplexity**  
  Measures how well the predicted event distribution matches the actual sequence.  
  - Lower perplexity = better predictive performance.

### **Early Stopping**
If validation loss does not improve for a fixed number of epochs ("patience"), the training halts to avoid overfitting.

---

## Hardware Consideration (PyTorch MPS Backend)

Training was designed to run efficiently on Apple Silicon systems using the **PyTorch MPS backend**.  
This setting emphasizes:

- Efficient memory management  
- Choosing appropriate model size  
- Maintaining reasonable training speeds  

particularly important because some alternative models (e.g., Transformers) have **quadratic memory requirements**, making them less practical on resource-constrained hardware.

