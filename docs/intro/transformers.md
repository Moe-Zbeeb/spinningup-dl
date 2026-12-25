# Part 7: Transformers

```{contents} Table of Contents
:depth: 2
```

Welcome to Part 7 of our introduction to deep learning! In [Part 6](self_attention.md), we computed one weighted average for each word. What if the same word needs two quite different pieces of information? In this part, we'll see

- how several attention heads can use the same sentence in different ways,
- how a Transformer keeps track of word order,
- which words the encoder and decoder can attend to,
- and how the decoder predicts the next word.

## Multi-Head Attention

Think back to *it* in Part 6. The word *animal* tells us who didn't cross the street. The word *tired* tells us why. How can we keep these two pieces of information separate when we update the vector for *it*?

A single **attention head** does the calculation from Part 6. It gives us one set of weights for *it*. If we increase the weight on *animal*, there's less weight left to distribute among the other words. With **multi-head attention**, we can learn several sets of weights for *it*, each with its own query, keys, and values.[^vaswani]

```{figure} ../_static/img/transformers/transformer_self-attention_visualization_2.png
:alt: Two heads use it as the query position. The orange head gives strong weight to The animal and the green head gives strong weight to the pieces of tired.
:width: 62%

Keep your eye on *it* on the right. Follow the orange lines to the beginning of the sentence, then the green ones to the end. Each color has its own weights that sum to one.[^alammar]
```

### Combining the Heads

Each head has its own matrices $W^Q$, $W^K$, and $W^V$. Even though all the heads receive the same input, they can give different scores to the same pair of words. They can also take different information from a word they both attend to.

```{figure} ../_static/img/transformers/transformer_attention_heads_z.png
:alt: The two input rows for Thinking Machines go to eight attention heads in parallel. Each head produces a matrix with two rows.
:width: 92%

Look at the first row of each output. All eight rows belong to *Thinking*. The second row of each output belongs to *Machines*.
```

The base model in the original paper uses eight heads. Each head returns $64$ numbers per position. We put the eight rows for *Thinking* side by side and do the same for *Machines*. That gives us $8 \times 64 = 512$ numbers per position. A learned matrix $W^O$ mixes the results,

$$
Z = \mathrm{Concat}(Z_0, \ldots, Z_7)\, W^O,
$$

where $Z_h$ is the output of head $h$. We still have two positions. The matrix $W^O$ maps $512$ features to $512$, so the result has the same shape as the input to the layer.

## The Encoder

The **Transformer** uses attention to pass information between positions without a recurrent network. In the original Transformer for translation, an encoder reads the source sentence and a decoder writes the translation. Let's follow the French sentence *Je suis étudiant* through the model.

### Word Order

Suppose we exchange the first and last words. What happens to the output for *suis*? If the only inputs are word embeddings, its query stays the same. The two keys trade places, so their weights trade places too. The values move with them. Adding the same terms in a different order gives exactly the same answer for *suis*.

A **positional encoding** gives the model a way to tell those sentences apart. Before the first layer we add a vector for each position to the embedding of the word there. Now if we move *Je* to the end, it gets a different vector.

```{figure} ../_static/img/transformers/transformer_positional_encoding_example.png
:alt: Je, suis, and étudiant each have a four-coordinate word embedding. A different four-coordinate positional vector is added to each one.
:width: 100%

In this illustration the top row stays in place when we move the words. The embeddings move with the words.
```

The original Transformer uses sines and cosines to make the position vectors. The [Transformer in the companion code](../models/transformer.md#quick-facts) learns them by backpropagation.

### An Encoder Layer

In the encoder, every position can attend to every position in the source sentence. After attention, we pass each row through the same feed-forward network. If you follow the row for *suis*, attention can bring in information from *Je* and *étudiant*. The feed-forward network works on the resulting row by itself.

```{figure} ../_static/img/transformers/Transformer_decoder.png
:alt: An encoder layer has self-attention followed by a feed-forward network. The decoder has an extra attention layer with an arrow from the encoder.
:width: 100%

Read from the bottom up. On the right, the decoder has two opportunities to use attention. Only one of them takes input from the encoder.
```

## The Decoder

We want the decoder to translate *Je suis étudiant* into *I am a student*. We'll treat each word as one token. Suppose the decoder has already written *I am*. To choose the next word, it can use the whole French sentence and the two English words it has written so far. The two attention layers in the decoder handle these two sources of information separately.

### Masked Self-Attention

During training we already have the whole translation. If we give it to the decoder all at once, how do we keep it from seeing the answer?

First we shift the translation by one position. We put a start symbol at the beginning of the input and ask each position to predict the next token.

| Decoder input | Can attend to | Predicts |
| --- | --- | --- |
| `<start>` | `<start>` | I |
| I | `<start>` I | am |
| am | `<start>` I am | a |
| a | `<start>` I am a | student |
| student | `<start>` I am a student | `<end>` |

Now read the third row. The query at *am* can use the key at *am* because the word we're trying to predict is *a*. If the query could look one position farther, it could simply copy the answer.

We enforce this rule with a **causal mask** $M$. We add it to the scores before taking the softmax,

$$
\begin{aligned}
M_{ij} &=
\begin{cases}
0 & \text{if } j \leq i, \\
-\infty & \text{if } j > i,
\end{cases} \\[6pt]
A &= \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right).
\end{aligned}
$$

Here $i$ is the query position and $j$ is the key position. The mask leaves the first three scores in row three alone. It sets the last two to $-\infty$. Since $e^{-\infty}=0$, the last two weights are zero and the first three share all the weight.

```{admonition} You Should Know
Setting a future score to zero would still give it a term of $e^0 = 1$ in the softmax. And if you zeroed out the weights after the softmax, the remaining weights would generally add up to less than one. Masking before the softmax takes care of both problems.
```

### Cross-Attention

Stay at *am* and follow its row to the next attention layer. This time we form the query from the decoder's current representation of *am*. We get all three keys and values from the encoder's output for *Je suis étudiant*. This is **cross-attention**. As in Part 6, we compare the query with each key, apply the softmax, and take a weighted average of the values.

Try counting the weights in that row. Self-attention has five columns, two of them masked. Cross-attention has three columns, one for each French word. If you draw the whole cross-attention matrix for this example, it has five rows and three columns. Each row still sums to one.

## From Attention to a Prediction

By the time we reach the top of the decoder, we have a vector at each position. We still need to turn that vector into a prediction about a word.

### Stacking the Layers

The original Transformer stacks six encoder layers and six decoder layers. Each has its own parameters. The figure goes back to *Thinking Machines* and shows two layers on each side so you can trace the connections.

```{figure} ../_static/img/transformers/transformer_resideual_layer_norm_3.png
:alt: Two encoder and two decoder layers with residual paths around each sublayer. The top encoder feeds cross-attention in both decoders. A linear layer and softmax sit above the decoders.
:width: 100%

Trace the dotted lines from the top of the encoder. Every decoder layer can consult the same encoded sentence, using its own projections.
```

The short paths around each sublayer are residual connections. In the original model we add the input of the sublayer to its output, then apply **layer normalization**, which normalizes the features within each position. The next sublayer receives the result.

### Two Uses of Softmax

Return to *I am*. We multiply the final vector at *am* by a learned matrix to get one score per word in the vocabulary. A softmax turns those scores into probabilities. This time, the entry we want to be large is the one for *a*.

Where did *a* come from? There's no separate word for it in *Je suis étudiant*. The softmax in cross-attention gave us a weight for each French position. The final softmax gives us a probability for each token in the English vocabulary. The decoder can give *a* a high probability even though it can't copy it from the source.

```{figure} ../_static/img/transformers/transformer_decoding_2.gif
:alt: The encoder reads Je suis étudiant once. The decoder adds one English word at a time to its input until it finishes I am a student.
:width: 100%

Watch the bottom right of the figure. Each word that comes out of the decoder becomes part of its input at the next step.
```

During training, the target in each row of the table tells us which probability to use in the [cross-entropy loss](../background/information_theory.md#cross-entropy). We can compute all the rows in parallel because the mask already rules out looking ahead. When we generate a translation, we have to choose a word before we can use it as input for the next step.

### A Decoder on Its Own

The companion code trains a **decoder-only Transformer** to predict the next character of a text. There is no separate source sentence, so the model uses masked self-attention and leaves out the encoder and cross-attention. The shift by one position works just as it did for the translation.

When you read the [equations for the companion model](../models/transformer.md#key-equations), you'll see that it normalizes the input to each sublayer. In the original Transformer, normalization comes after the residual addition. The companion model also uses fewer heads by default, four in each layer.

## Recap

You can now tell what an attention layer does by asking where its queries come from, where its keys and values come from, and which positions the mask allows. You also saw how several heads combine their results and how the decoder turns a row of features into a prediction. To follow the calculation in code, start with the [Transformer forward pass](../models/transformer.md#pseudocode).

[^vaswani]: Vaswani and others, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.

[^alammar]: The translation example and illustrations are from Jay Alammar, *The Illustrated Transformer* (2018), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The illustrations and animation are reproduced unchanged.
