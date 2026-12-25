# Part 6: Self-Attention

```{contents} Table of Contents
:depth: 2
```

Welcome to Part 6 of our introduction to deep learning! In [Part 5](sequence_models.md#attention-model), a decoder used attention to look back at a sentence it was translating. What if we let the words in the sentence look at one another as we read it? That's how a Transformer uses self-attention.[^vaswani] In this part, we'll see

- how a word gets information from the words around it,
- what queries, keys, and values do,
- how to compute the output at one position by hand,
- and how to do the same calculation for every position at once.

## Self-Attention

Read the following sentence, stopping at the word *it*.[^alammar]

> The animal didn't cross the street because it was too tired

What does *it* refer to? Up to that point, both the animal and the street are possibilities. By the time you get to *tired*, the answer is clear. To represent *it* well, it helps to have information from both sides of the word.

In **self-attention**, each position in a sequence takes a weighted average of vectors from that same sequence. The weights depend on which position we're working on. The word *it* gets one set of weights, *street* gets another, and so on. For now, we'll let every word look at the whole sentence.

```{figure} ../_static/img/self_attention/transformer_self-attention_visualization.png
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

```{figure} ../_static/img/self_attention/transformer_self_attention_vectors.png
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

```{figure} ../_static/img/self_attention/self-attention-output.png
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

```{figure} ../_static/img/self_attention/self-attention-matrix-calculation-2.png
:alt: A two-row query matrix times a transposed key matrix gives two scores per row. After scaling and softmax, multiplying by the two rows of values gives two output rows.
:width: 88%

The two rows of $Z$ belong to *Thinking* and *Machines*, in that order. The width of $Z$ comes from the values, which can have a different width from the keys.
```

```{admonition} You Should Know
Does *Machines* give *Thinking* a weight of $0.12$ in return? To find out, we need the second row. This time $q_2 \cdot k_1$ competes with $q_2 \cdot k_2$. Each row sums to one. The columns needn't.
```

## Recap

You can now read one row of an attention matrix and use it to compute the output at that position. In [Part 7](transformers.md), we'll return to *it* and see how a Transformer can give weight to *animal* and *tired* in two different ways at once.

[^vaswani]: Vaswani and others, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.

[^alammar]: The quoted sentence, the *Thinking Machines* example, and the illustrations are from Jay Alammar, *The Illustrated Transformer* (2018), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The illustrations are reproduced unchanged.
