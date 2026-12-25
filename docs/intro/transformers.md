# Part 6: Transformers

```{contents} Table of Contents
:depth: 2
```

Welcome to Part 6 of our introduction to deep learning! In [Part 5](sequence_models.md#attention-model), a decoder used attention to look back at a sentence it was translating. What if we used attention to read the sentence, too? A **Transformer** uses attention to pass information between positions without a recurrent network.[^vaswani] In this part, we'll see

- how self-attention lets a word draw on the words around it,
- how to use queries, keys, and values to compute one row of attention by hand,
- how to do the same calculation for all positions at once,
- why we might want several attention heads,
- how the encoder keeps track of word order,
- and how the decoder uses attention to predict the next word.

## Self-Attention

Read the following sentence, stopping at the word *it*.[^alammar]

> The animal didn't cross the street because it was too tired

What does *it* refer to? Up to that point, both the animal and the street are possibilities. By the time you get to *tired*, the answer is clear. To represent *it* well, it helps to have information from both sides of the word.

In **self-attention**, each position in a sequence takes a weighted average of vectors from that same sequence. The weights depend on which position we're working on. The word *it* gets one set of weights, *street* gets another, and so on. For now, we'll let every word look at the whole sentence.

```{figure} ../_static/img/transformers/transformer_self-attention_visualization.png
:alt: The word it is selected on the right. Orange lines connect it to the input on the left, with strong weights on The and animal.
:width: 62%

Read from the selected word on the right to the words on the left. The darker the shading, the more weight that position gets in the average for *it*.
```

The picture shows one set of weights in a trained Transformer. Some words occupy several positions. For instance, *tired* breaks into *tire* and *d*. We call the unit at one position a **token**. To keep the arithmetic simple, we'll use two words that each take up one position.

## Queries, Keys, and Values

Take the phrase *Thinking Machines*. Suppose we're working on *Thinking*. We need to decide how much information to take from *Machines*, and we need to know what information it can supply. We use different vectors for these two jobs.

- The **query** $q_1$ describes what we're looking for at the first position.
- The **key** $k_2$ is what we compare $q_1$ with to score the second position.
- The **value** $v_2$ is the vector the second position contributes to the average.

The first position can also attend to itself, so we need $k_1$ and $v_1$. When we work on *Machines*, we'll use its query $q_2$ with the same two keys and values.

```{figure} ../_static/img/transformers/transformer_self_attention_vectors.png
:alt: Each input vector, for Thinking and Machines, gives a purple query, an orange key, and a blue value. The same three projection matrices apply to both words.
:width: 84%

Read down a column to see what one word supplies. To compute the output for *Thinking*, take the first purple vector, both orange vectors, and both blue vectors.
```

Where do the three vectors come from? In Part 1, we put a training example in each column. Here we're working with a single sequence, and we put one token in each row. We multiply the input row $x_i$ at position $i$ by three learned matrices,

$$
q_i = x_i W^Q, \qquad k_i = x_i W^K, \qquad v_i = x_i W^V.
$$

We use the same $W^Q$, $W^K$, and $W^V$ at every position. We learn them by backpropagation along with the rest of the network. Once the network is trained, these matrices stay fixed as we read a new sentence. The queries, keys, and values change with the input.

## One Row of Attention

Let's compute the output $z_1$ for *Thinking*. It plays the same role as the context $c^{\langle 1 \rangle}$ in Part 5. We'll first find the two weights and then use them to combine the two values.

### From Scores to Weights

Hold $q_1$ fixed and take its dot product with each key. In the example below, the two dot products are

$$
q_1 \cdot k_1 = 112, \qquad q_1 \cdot k_2 = 96.
$$

A dot product adds up one product per coordinate. As we use more coordinates, the scores can spread farther apart and make the softmax put nearly all the weight on one position. In **scaled dot-product attention**, we divide each score by $\sqrt{d_k}$, where $d_k$ is the number of coordinates in a query or key.

The drawings show just three boxes per key to save space. In this example $d_k = 64$, so we divide by $8$. The two scores become $14$ and $12$. Applying the [softmax](improving_networks.md#softmax) gives the first weight,

$$
\alpha^{\langle 1,1 \rangle}
= \frac{e^{14}}{e^{14}+e^{12}}
= \frac{1}{1+e^{-2}}
\approx 0.88.
$$

That leaves about $0.12$ for *Machines*. You can see what the scaling did by looking at the gap between the scores. Without scaling, the gap is $16$, and the first weight is $1/(1+e^{-16})$, almost exactly one. Dividing by $8$ brought the gap down to $2$, leaving room for *Machines* to contribute.

### From Weights to Values

Multiply each value by its weight and add the results. The output at the first position is

$$
z_1 \approx 0.88\,v_1 + 0.12\,v_2.
$$

Each coordinate of $z_1$ is a weighted average of the corresponding coordinates of $v_1$ and $v_2$. We use the same two weights for every coordinate.

```{figure} ../_static/img/transformers/self-attention-output.png
:alt: The first query scores the keys at 112 and 96. Scaling gives 14 and 12. Softmax gives weights of 0.88 and 0.12, which multiply the two values to produce the first output.
:width: 80%

Follow the black outline down to $z_1$. The calculation reaches across to *Machines* for its key and its value. Its query is outside the outline.
```

What would happen if we changed $v_2$ and left both keys and the query alone? The weights would stay the same. The output would change by about $0.12$ times the change in $v_2$. Changing $k_2$ could change the weights on *both* values, because both weights have the same denominator.

## All Positions at Once

We still need $z_2$. We could repeat the calculation with $q_2$, but both queries are already available. Stack the queries as rows of $Q$, the keys as rows of $K$, and the values as rows of $V$. One matrix multiplication gives us all four dot products,

$$
QK^{\top} =
\begin{bmatrix}
q_1 \cdot k_1 & q_1 \cdot k_2 \\
q_2 \cdot k_1 & q_2 \cdot k_2
\end{bmatrix}.
$$

Read across a row to keep the query fixed. Read down a column to see how different queries score the same key. We scale the scores and apply a separate softmax to each row to get the **attention matrix** $A$. Then we multiply by $V$,

$$
\begin{aligned}
A &= \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right), \\
Z &= AV.
\end{aligned}
$$

Entry $A_{ij}$ is the weight $\alpha^{\langle i,j\rangle}$ from Part 5. Row $i$ of $Z$ is the output $z_i$. You can check the first row of the product by hand. It gives exactly the weighted average we just worked out, before rounding.

```{figure} ../_static/img/transformers/self-attention-matrix-calculation-2.png
:alt: A two-row query matrix times a transposed key matrix gives two scores per row. After scaling and softmax, multiplying by the two rows of values gives two output rows.
:width: 88%

The two rows of $Z$ belong to *Thinking* and *Machines*, in that order. The width of $Z$ comes from the values, which can have a different width from the keys.
```

```{admonition} You Should Know
Does *Machines* give *Thinking* a weight of $0.12$ in return? To find out, we need the second row. This time $q_2 \cdot k_1$ competes with $q_2 \cdot k_2$. Each row sums to one. The columns needn't.
```

## Multi-Head Attention

Think back to *it* in our first sentence. The word *animal* tells us who didn't cross the street. The word *tired* tells us why. How can we keep these two pieces of information separate when we update the vector for *it*?

So far, we've computed one weighted average at each position. That's the output of a single **attention head**. If we increase the weight on *animal*, there's less weight left to distribute among the other words. With **multi-head attention**, we can learn several sets of weights for *it*, each with its own query, keys, and values.

```{figure} ../_static/img/transformers/transformer_self-attention_visualization_2.png
:alt: Two heads use it as the query position. The orange head gives strong weight to The animal and the green head gives strong weight to the pieces of tired.
:width: 62%

Keep your eye on *it* on the right. Follow the orange lines to the beginning of the sentence, then the green ones to the end. Each color has its own weights that sum to one.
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

In the original Transformer, an encoder reads the source sentence and a decoder writes the translation. Let's follow the French sentence *Je suis étudiant* through the model.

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

Stay at *am* and follow its row to the next attention layer. This time we form the query from the decoder's current representation of *am*. We get all three keys and values from the encoder's output for *Je suis étudiant*. This is **cross-attention**. As in self-attention, we compare the query with each key, apply the softmax, and take a weighted average of the values.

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

You can now compute one row of attention by hand and see how a Transformer combines the outputs of several heads. To see which words the decoder can use for its next prediction, ask where each layer gets its queries, keys, and values and which positions the mask allows. To follow the calculation in code, start with the [Transformer forward pass](../models/transformer.md#pseudocode).

[^vaswani]: Vaswani and others, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.

[^alammar]: The quoted sentence, the *Thinking Machines* and translation examples, and the illustrations are from Jay Alammar, *The Illustrated Transformer* (2018), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The illustrations and animation are reproduced unchanged.
