# Intro to Perceptrons & Neural Networks

<!-- ::subtitle[Frontiers & Challenges in Data / AI] -->
::title-meta[presenter=Raj Saha, PhD]

---

::section-label[Overview]
## Contents

- Perceptrons
  - weighted sums and thresholds
  - decision boundaries
  - learning AND
  - why XOR needs more than one perceptron
- Neural Networks
  - ReLU units
  - forward passes
  - training and loss
- Large Language Models
- Challenges
- A Paradigm Shift

---

::section-label[Perceptrons]
## What is a perceptron?

::cols[2]

A perceptron is a simple computational unit for binary classification.

It takes input values, multiplies them by weights, adds a bias, and applies a threshold rule to produce an output.

The core idea is simple: a perceptron learns a boundary that separates one class from another.

::col-break

::visual[id=nn-perceptron; slot=compute-static; instance=perceptron-binary; minHeight=520; aspectRatio=auto]

---

::section-label[Perceptrons]
## Binary inputs: weighted sum and threshold

::cols[2]

Start with the simplest case: two binary inputs.

For each row, the perceptron computes:

$$
z = w_1x_1 + w_2x_2 + b
$$

Then it turns that score into a binary prediction:

$$
\hat{y} =
\begin{cases}
1 \quad \text{if } z \ge 0 \\
0 \quad \text{if } z < 0
\end{cases}
$$

::col-break

::visual[id=nn-perceptron; slot=compute; instance=perceptron-binary; minHeight=520; aspectRatio=auto]

---

::section-label[Perceptrons]
## AND gate: only four possible rows

::cols[2]

With two binary inputs, there are only $2^2 = 4$ possible input rows.

| $x_1$ | $x_2$ | $y$ |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 0 |
| 1 | 0 | 0 |
| 1 | 1 | 1 |

Training cycles through these rows and adjusts the line when a row is misclassified.

::col-break

::visual[id=nn-perceptron; slot=and; instance=perceptron-binary; minHeight=640; aspectRatio=auto]

---

::section-label[Perceptrons]
## Training the AND perceptron

::cols[2]

One training step uses one row of the truth table.

The perceptron predicts $\hat{y}$, compares it to the target $y$, and computes:

$$
e = y - \hat{y}
$$

If $e \ne 0$, the weights and bias are nudged:

$$
w_i \leftarrow w_i + \eta e x_i
$$

$$
b \leftarrow b + \eta e
$$

Here, $\eta$ is the learning rate: it controls the size of each correction step.

::col-break

::visual[id=nn-perceptron; slot=learn; instance=perceptron-binary; minHeight=640; aspectRatio=auto]

---

::section-label[Perceptrons]
## The learned boundary is not unique

::cols[2]

For AND, many values of $w_1$, $w_2$, and $b$ work.

One valid solution is:

$$
w_1 = 1, \quad w_2 = 1, \quad b = -1.5
$$

This works because all four rows satisfy the threshold rule.

The goal is not to find the only possible line. The goal is to find a line that separates the positive row from the negative rows.

::col-break

::visual[id=nn-perceptron; slot=and-solution; instance=perceptron-solution; minHeight=640; aspectRatio=auto]

---

::section-label[Perceptrons]
## Continuous inputs: pass/fail prediction

::cols[2]

A perceptron is not limited to binary inputs.

For example, inputs could be continuous measurements:

- $x_1 =$ hours studied
- $x_2 =$ hours slept
- $y =$ pass or fail

The same score equation still applies:

$$
z = w_1x_1 + w_2x_2 + b
$$

Now the training set can contain many points, not just four truth-table rows.

::col-break

::visual[id=nn-perceptron; slot=pass; instance=perceptron-pass; minHeight=640; aspectRatio=auto]

---

::section-label[Perceptrons]
## Training with many continuous examples

::cols[2]

The training rule is the same.

Each step picks one labeled student example, predicts pass/fail, computes the error, and moves the boundary if needed.

The update rule is unchanged:

$$
e = y - \hat{y}
$$

$$
w_i \leftarrow w_i + \eta e x_i
$$

$$
b \leftarrow b + \eta e
$$

Here, $\eta$ is the learning rate: it controls how large each correction step is.

If the example is already classified correctly, $e = 0$, so no update is made. Otherwise, the weights and bias shift the boundary toward correctly classifying that example.

::col-break

::visual[id=nn-perceptron; slot=pass-learn; instance=perceptron-pass; minHeight=640; aspectRatio=auto]

---

::section-label[Perceptrons]
## The XOR limitation

::cols[2]

A single perceptron can only draw one straight boundary.

That works for linearly separable problems such as AND.

| $x_1$ | $x_2$ | $y$ |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

But XOR cannot be separated by one line. This limitation motivates adding layers and nonlinear transformations.

::col-break

::visual[id=nn-perceptron; slot=xor; instance=perceptron-binary; minHeight=640; aspectRatio=auto]

---

# Neural Networks

---

::section-label[Neural Networks]
## From perceptrons to networks

A neural network connects many simple units together.

Each layer transforms the representation of the data, and later layers combine those transformed features to make a prediction.

The key change is that multiple units and nonlinear activations allow the model to represent much richer shapes than a single straight line.

---

::section-label[Neural Networks]
## ReLU as a simple nonlinear unit

::cols[2]

A ReLU unit applies the function:

$$
\operatorname{ReLU}(x) =
\begin{cases}
x \quad \text{if } x \ge 0 \\
0 \quad \text{if } x < 0
\end{cases}
$$

A shifted and scaled ReLU can be written:

$$
y = m \cdot \operatorname{ReLU}(x + b)
$$

Here, $m$ changes the slope and $b$ shifts the hinge along the x-axis.

::col-break

::visual[id=nn-relu-network; slot=relu; instance=relu-demo; minHeight=520; aspectRatio=auto]

---

::section-label[Neural Networks]
## Combining ReLU units

::cols[2]

A small neural network can combine many shifted and scaled ReLUs.

For one input data point $x_i$, hidden unit $j$ computes:

$$
h_{ij} = \operatorname{ReLU}(x_i + b_j)
$$

That unit contributes:

$$
m_j h_{ij}
$$

The network output is the sum across ReLU units:

$$
\hat{y}_i = \sum_{j=1}^{n} m_j h_{ij}
$$

Here, $i$ indexes data points and $j$ indexes ReLU units.

::col-break

::visual[id=nn-relu-network; slot=basis; instance=relu-demo; minHeight=520; aspectRatio=auto]

---

::section-label[Neural Networks]
## Forward pass: from input to output

::cols[2]

For a single input data point $x_i$, each ReLU unit has its own shift $b_j$:

$$
h_{ij} = \operatorname{ReLU}(x_i + b_j)
$$

The output layer scales each activation by $m_j$ and sums over hidden units:

$$
\hat{y}_i = \sum_{j=1}^{n} m_j h_{ij}
$$

So $i$ tells us which data point we are evaluating, while $j$ tells us which ReLU unit is contributing.

::col-break

![Forward pass diagram](../../../visuals/nn-relu-network/forward-base.svg)

---

::section-label[Neural Networks]
## Training: reduce the loss

::cols[2]

Training compares predictions to data using a loss function, such as mean squared error across data points:

$$
L = \frac{1}{N}\sum_{i=1}^{N} (\hat{y}_i - y_i)^2
$$

Backpropagation computes how each parameter contributed to the error. Gradient descent then adjusts the parameters:

$$
\theta \leftarrow \theta - \eta \nabla_\theta L
$$

Here, $\theta$ means all trainable weights and biases, $\eta$ is the learning rate, and $\nabla_\theta L$ is the gradient: the direction of steepest increase in loss with respect to the parameters.

Gradient descent subtracts this gradient so the parameters move downhill, toward lower loss.

::col-break

::visual[id=nn-relu-network; slot=train; instance=relu-demo; minHeight=520; aspectRatio=auto]

---

::section-label[Neural Networks]
## Function fitting over epochs

::cols[2]

At the beginning of training, the prediction curve is usually poor.

With repeated updates, the ReLU components shift and rescale so their sum better matches the data.

The model does not know the true function. It only sees noisy training points and tries to minimize error.

::col-break

::visual[id=nn-relu-network; slot=train; instance=relu-demo; minHeight=520; aspectRatio=auto]

---

# Large Language Models

---

::section-label[Large Language Models]
## From neural networks to language models

A language model is a neural network trained on text.

Text is split into small pieces called tokens. Given a sequence of tokens, the model predicts likely next tokens.

At a high level:

$$
\text{context tokens} \rightarrow P(\text{next token})
$$

More explicitly, the model estimates:

$$
P(x_{t+1} \mid x_1, \ldots, x_t)
$$

Generation repeats this prediction one token at a time.

---

::section-label[Large Language Models]
## Tokens become vectors: embeddings

::cols[2]

Neural networks cannot directly process words as words. They process numbers. An embedding maps each token to a learned vector:

$$
\text{token}_i \rightarrow e_i
$$

Nearby vectors often represent tokens used in similar contexts.

Vector directions can encode relationships, such as country → capital: USA → Washington DC and UK → London.

::col-break

::visual[id=nn-llm; slot=embeddings; instance=llm-demo; minHeight=520; aspectRatio=auto]

---

::section-label[Large Language Models]
## Attention: choosing relevant context

::cols[2]

Transformers use attention to let each token look at other tokens in the context.

Attention does not mean human understanding. It is a learned weighting mechanism.

For a selected token, the model assigns larger weights to context tokens that are more useful for computing its next representation.

Conceptually:

$$
\text{new token vector} = \sum_i \text{attention weight}_i \cdot \text{value vector}_i
$$

::col-break

::visual[id=nn-llm; slot=attention; instance=llm-demo; minHeight=520; aspectRatio=auto]

---

::section-label[Large Language Models]
## Generation: repeated next-token prediction

::cols[2]

A transformer repeatedly updates token representations using attention plus feed-forward layers.

At the end, the model produces probabilities for the next token:

$$
\text{tokens} \rightarrow \text{embeddings} \rightarrow \text{attention layers} \rightarrow \text{output probabilities}
$$

One token is selected, appended to the prompt, and the process repeats.

The model is not retrieving a fixed answer. It is repeatedly predicting likely continuations from learned patterns.

::col-break

::visual[id=nn-llm; slot=next-token; instance=llm-demo; minHeight=520; aspectRatio=auto]

---

# Frontiers & Challenges

---

::section-label[Challenges]
## What AI is good for

In its current form, AI is often useful for:

- tedious or repetitive tasks
- summarization and drafting
- pattern recognition
- automating small workflows
- helping individuals work faster

---

::section-label[Challenges]
## What AI is not good for

AI systems can still struggle with:

- reasoning reliably outside familiar patterns
- knowing when they are wrong
- understanding causality
- handling ambiguous goals
- replacing human judgment in high-stakes settings

---

::section-label[A Paradigm Shift]
## A Paradigm Shift

AI is not only a technical shift. It changes how work, creativity, ownership, and trust are organized.

Questions to keep asking:

- **Use:** Are we augmenting human work, replacing labor, replacing creativity, or changing who gets paid?
- **Power:** Who owns the models, data, compute, and platforms? Who profits from them?
- **Reality:** Synthetic media enters an information ecosystem already shaped by misinformation and eroding trust.

> “I’m worried about this sort of postfact world, but that’s fundamentally not an AI problem.” — [Hany Farid](https://www.science.org/content/article/deepfakes-are-everywhere-godfather-digital-forensics-fighting-back)

The paradigm shift is real. The challenge is to build AI with accountability, transparency, and public benefit — not just capability.
