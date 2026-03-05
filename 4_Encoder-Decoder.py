

import numpy as np
import tensorflow as tf
# Sequential لانا نبني مدل نموذج مو طبقات مثل 
from keras.models import Model 
from keras.layers import Input, LSTM, Dense

# -----------------------------------------------------------------

'''
🧱 2. Prepare Dummy Data

We'll make small sample pairs like:

"hi" → "salut"
"hello" → "bonjour"
"how are you" → "comment ça va"

For simplicity, we’ll encode characters instead of words.'''
# Sample data (English → عربي) المطلوب يفهم انه
input_texts = ["hi", "hello", "how are you"]   # المدخلات 
target_texts = ["هلا", "مرحبا", "كيف حالك"]    # المخرجات المطلوبة 

# Add start & end tokens for decoding
# يخلي كل كلمة من المخرجات قبلها فراغ و الكلمة الي بعدها تحت و يحفض في لست 
# ليش الله اعلم 
target_texts = ['\t' + txt + '\n' for txt in target_texts]

# شوف ليش اصلا يحتاج هذا الشي و افهم اصلا ايش يسوي 
'''🔡 3. Create Character Vocabulary

What it does:

"".join(input_texts) joins all sentences in input_texts into one long string.

Example: ["hi", "hello"] → "hihello"

set(...) extracts the unique characters.

Example: {'h', 'i', 'e', 'l', 'o'}

list(...) converts the set into a list.

sorted(...) sorts them alphabetically for consistent indexing.

📘 Result: a list of all unique characters in your input language (English here).


✅ Same logic — but this time it extracts all unique characters from your target language (French in our demo).
📘 Result: the model knows which symbols can appear in the output.


✅ Counts how many unique characters exist in the input/output vocabularies.
📘 Why it matters:
These numbers define the input and output dimensions of your model — how many “columns” your one-hot vectors will have.

Example:

Input language has 26 letters → num_encoder_tokens = 26

Output language has 35 letters → num_decoder_tokens = 35

So your input data will have shape like (samples, sequence_length, 26).


✅ Finds the longest sentence length in both input and output.
📘 Why it matters:
You’ll use these lengths to define your tensors (number of time steps for each sequence).

Example:

["hi", "hello", "how are you"] → max length = 11

So all input sequences are padded/truncated to length 11.

✅ Just prints how many unique tokens (characters) each side has — a sanity check.

'''
input_characters = sorted(list(set("".join(input_texts))))
target_characters = sorted(list(set("".join(target_texts))))
num_encoder_tokens = len(input_characters)
num_decoder_tokens = len(target_characters)
max_encoder_seq_length = max(len(txt) for txt in input_texts)
max_decoder_seq_length = max(len(txt) for txt in target_texts)

print("Input tokens:", num_encoder_tokens)
print("Output tokens:", num_decoder_tokens)


'''4. Vectorize Data

Convert each character to one-hot vectors.

Fantastic question, Mohammad 👏
This part of the Seq2Seq example is where the magic of data preparation happens — converting text into the numerical format the neural network understands.

Let’s break it line-by-line and visually so you get it 100%.

🧩 Big Picture

Neural networks don’t understand words or letters — they only understand numbers.
So before training, we must convert sentences (like "hi") into 3D numeric tensors.

Shape:

(samples, sequence_length, vocab_size)


Each character (or word) is represented as a one-hot vector — a vector full of zeros except for one 1 marking that specific symbol.

Example:
If vocab = ['a', 'b', 'c'], then:

a → [1,0,0]
b → [0,1,0]
c → [0,0,1]

🧱 Step-by-Step Breakdown
1️⃣ Build Character-to-Index Maps
input_token_index = dict([(char, i) for i, char in enumerate(input_characters)])
target_token_index = dict([(char, i) for i, char in enumerate(target_characters)])
✅ What it does:
Creates a dictionary mapping each character to a unique integer index.

Example:

input_characters = [' ', 'a', 'e', 'h', 'i', 'l', 'o', 'r', 'u', 'w', 'y']
input_token_index = {' ':0, 'a':1, 'e':2, 'h':3, 'i':4, 'l':5, 'o':6, 'r':7, 'u':8, 'w':9, 'y':10}



Why: This lets you easily find the numeric ID of each character.

2️⃣ Create Empty NumPy Arrays
encoder_input_data = np.zeros((len(input_texts), max_encoder_seq_length, num_encoder_tokens), dtype="float32")
decoder_input_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype="float32")
decoder_target_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype="float32")


✅ What it does:

Creates three big “grids” (3D arrays) filled with zeros.

Later, we’ll fill some of those zeros with 1s.

Shape explanation:

Variable	Purpose	Shape
encoder_input_data	English input sequences	(samples, max_input_len, input_vocab_size)
decoder_input_data	French input (for decoder)	(samples, max_output_len, output_vocab_size)
decoder_target_data	French output (expected target)	(samples, max_output_len, output_vocab_size)



Fill in the One-Hot Encodings
for i, (input_text, target_text) in enumerate(zip(input_texts, target_texts)):
    for t, char in enumerate(input_text):
        encoder_input_data[i, t, input_token_index[char]] = 1.0


✅ What happens:
For each sample i, each time step t, and each character char in that sample:

It looks up the character index.

It puts 1.0 in the correct cell of the 3D tensor.

So "hi" becomes something like:

encoder_input_data[0] =
[[0,0,0,1,0,0,0,0,0,0,0],   # 'h'
 [0,0,0,0,1,0,0,0,0,0,0]]   # 'i'

4️⃣ Decoder Input and Target
for t, char in enumerate(target_text):
    decoder_input_data[i, t, target_token_index[char]] = 1.0
    if t > 0:
        decoder_target_data[i, t - 1, target_token_index[char]] = 1.0


✅ This part is crucial:

The decoder_input_data is what we feed into the decoder.

The decoder_target_data is what the model should learn to predict at each time step.

📘 Why the t > 0 and t - 1?
Because during training, the decoder learns to predict the next character given all previous ones.

Example (target text = "\tsalut\n")

Time Step	Decoder Input	Expected Output (Target)
t=0	\t (start)	s
t=1	s	a
t=2	a	l
t=3	l	u
t=4	u	t
t=5	t	\n (end)

So we shift the target one step forward.

🔁 Why Do We Need Both decoder_input_data and decoder_target_data?

Because of teacher forcing 👇

During training:

We feed the actual previous output (the ground-truth) to help the decoder learn faster.

At test time, we only use the predicted outputs to generate the next ones.

So:

decoder_input_data = what we give to the decoder

decoder_target_data = what we expect it to predict

🧮 Visualization Example

Let’s visualize one example if your input_texts = ["hi"] and vocab = [h,i]

encoder_input_data (1, 2, 2):
[[[1,0],
  [0,1]]]


Means:

1 sample

2 characters (“h”, “i”)

Each represented as one-hot over 2 symbols

🧭 Summary
Variable	Meaning	Example
input_token_index	Character → index map	'h': 3
encoder_input_data	One-hot of input text	Shape (samples, max_input_len, vocab_in)
decoder_input_data	Decoder’s input (teacher forcing)	Shape (samples, max_output_len, vocab_out)
decoder_target_data	Expected next characters	Same shape as decoder input, but shifted by 1

'''
input_token_index = dict([(char, i) for i, char in enumerate(input_characters)])
target_token_index = dict([(char, i) for i, char in enumerate(target_characters)])

encoder_input_data = np.zeros((len(input_texts), max_encoder_seq_length, num_encoder_tokens), dtype="float32")
decoder_input_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype="float32")
decoder_target_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype="float32")

for i, (input_text, target_text) in enumerate(zip(input_texts, target_texts)):
    for t, char in enumerate(input_text):
        encoder_input_data[i, t, input_token_index[char]] = 1.0
    for t, char in enumerate(target_text):
        decoder_input_data[i, t, target_token_index[char]] = 1.0
        if t > 0:
            decoder_target_data[i, t - 1, target_token_index[char]] = 1.0


'''Perfect — this is a Sequence-to-Sequence (Seq2Seq) model implemented using Keras and LSTM (Long Short-Term Memory) networks.
Let’s break it down step-by-step, so you fully understand what every line does 👇

🧠 Overall Concept

A Seq2Seq model takes a sequence of inputs (like a sentence in one language) and generates a sequence of outputs (like the translated sentence in another language).

It has two parts:

Encoder → processes the input sequence and summarizes it into a hidden state.

Decoder → uses that hidden state to generate the output sequence step by step.

🔧 Step-by-Step Code Explanation
1. Define the hidden dimension
latent_dim = 256  # LSTM hidden units


latent_dim is the number of hidden units (neurons) in the LSTM layer.

A higher value allows the network to capture more complex patterns, but uses more memory and training time.

2. Encoder
encoder_inputs = Input(shape=(None, num_encoder_tokens))


This creates a placeholder for the input data (e.g., words in one language).

None → variable sequence length (the model can handle sentences of any length).

num_encoder_tokens → number of features per timestep (for text, often the size of the one-hot vector or embedding dimension).

encoder_lstm = LSTM(latent_dim, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)


Defines an LSTM layer with latent_dim hidden units.

return_state=True → the LSTM returns:

encoder_outputs: all hidden outputs for each time step (we won’t use it here).

state_h: final hidden state.

state_c: final cell state.

These two states (state_h, state_c) summarize the input sequence — they’re the “memory” of the encoder.

encoder_states = [state_h, state_c]


We save these states to feed into the decoder, so it knows what the input sequence means.

3. Decoder
decoder_inputs = Input(shape=(None, num_decoder_tokens))


Placeholder for the output sequence (like the translated words), shifted by one timestep (because we predict the next word).

decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)


The decoder LSTM must output a sequence, because we need predictions for each timestep.

return_state=True again because we might reuse its states later during inference.

decoder_outputs, _, _ = decoder_lstm(decoder_inputs, initial_state=encoder_states)


The decoder starts from the encoder’s final state (the context).

It processes the decoder inputs (like the previous word in translation) to generate the next output.

decoder_dense = Dense(num_decoder_tokens, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)


Dense layer maps the decoder LSTM outputs to a probability distribution over all possible output tokens (vocabulary words).

softmax ensures the probabilities sum to 1 — we pick the token with the highest probability as the output word.

4. Combine Encoder and Decoder into a Model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)


This defines the full Seq2Seq model, taking both:

the input sequence (encoder inputs)

and the target sequence shifted by one step (decoder inputs)

It outputs the predicted sequence.

5. Compile the Model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


optimizer='adam' → efficient optimization algorithm.

loss='categorical_crossentropy' → used for multi-class classification (predicting a word among many possible words).

metrics=['accuracy'] → to track how well predictions match targets.

6. Summary
model.summary()


Prints the architecture (number of layers, parameters, etc.).

🧩 Summary of Data Flow
Step	Data	Description
1	encoder_inputs	Input sequence (e.g., “Hello”)
2	encoder_lstm	Encodes sequence → produces context (state_h, state_c)
3	decoder_inputs	Previous output sequence (e.g., “Bonjour <start>”)
4	decoder_lstm	Generates next token using context
5	decoder_dense	Converts LSTM outputs into word probabilities
6	model	Learns to predict translated sequences
📘 Example Use Case

Let’s say you want to build a machine translation model from English → French:

Input: “How are you?”

Target: “Comment ça va ?”

During training:

Encoder reads “How are you?”

Decoder learns to output “Comment”, then “ça”, then “va”, etc.'''
latent_dim = 256  # LSTM hidden units

# Encoder
# state_c => الحالة الحالية
# state_h => الحالة السابقة ايش كان عندي
encoder_inputs = Input(shape=(None, num_encoder_tokens))
encoder_lstm = LSTM(latent_dim, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None, num_decoder_tokens))
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(decoder_inputs, initial_state=encoder_states)
decoder_dense = Dense(num_decoder_tokens, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Combined model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()
''' summary التفاصيل
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┓
┃ Layer (type)        ┃ Output Shape      ┃    Param # ┃ Connected to      ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━┩
│ input_layer         │ (None, None, 11)  │          0 │ -                 │
│ (InputLayer)        │                   │            │                   │
├─────────────────────┼───────────────────┼────────────┼───────────────────┤
│ input_layer_1       │ (None, None, 17)  │          0 │ -                 │
│ (InputLayer)        │                   │            │                   │
├─────────────────────┼───────────────────┼────────────┼───────────────────┤
│ lstm (LSTM)         │ [(None, 256),     │    274,432 │ input_layer[0][0] │
│                     │ (None, 256),      │            │                   │
│                     │ (None, 256)]      │            │                   │
├─────────────────────┼───────────────────┼────────────┼───────────────────┤
│ lstm_1 (LSTM)       │ [(None, None,     │    280,576 │ input_layer_1[0]… │
│                     │ 256), (None,      │            │ lstm[0][1],       │
│                     │ 256), (None,      │            │ lstm[0][2]        │
│                     │ 256)]             │            │                   │
├─────────────────────┼───────────────────┼────────────┼───────────────────┤
│ dense (Dense)       │ (None, None, 17)  │      4,369 │ lstm_1[0][0]      │
└─────────────────────┴───────────────────┴────────────┴───────────────────┘
'''

# -----------------------------------------------------------------

# التدريب
model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    batch_size=2,
    epochs=500,
    validation_split=0.2,
    verbose=0
)
print("✅ Training complete!")

# -----------------------------------------------------------------

'''🧩 7. Build the Inference (Translation) Models

After training, we need separate models for encoding and decoding.
Of course — this section of code is from a Seq2Seq (Sequence-to-Sequence) model built using Keras (TensorFlow backend).
It defines two separate models for inference (prediction) after training:

an encoder model

and a decoder model

Let’s go line by line 👇

🔹 Background

In a Seq2Seq model (used for translation, text generation, etc.):

The Encoder processes the input sequence (e.g., a sentence in English) and compresses its information into hidden states.

The Decoder uses those hidden states to generate the output sequence (e.g., a sentence in French), one token at a time.

During training, the encoder and decoder are connected together in one big model.

During inference (testing), you must separate them — because you’ll need to feed the decoder’s own outputs back into itself step by step.

🧩 Part 1: Encoder model
encoder_model = Model(encoder_inputs, encoder_states)


encoder_inputs → Input sequence (e.g., one-hot encoded words)

encoder_states → [state_h, state_c], the two LSTM states at the final timestep (hidden and cell states)

✅ So this model takes an input sequence and outputs its internal representation (states).
You’ll use these states to initialize the decoder when predicting.

🧩 Part 2: Decoder setup for inference

We need to build a decoder model that:

Takes one token at a time as input

Uses the previous states

Returns:

The predicted next token

The next states to be fed into the next timestep

🧱 Decoder state inputs
decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]


These are placeholders for the decoder’s previous timestep states.
At inference time, we’ll keep passing these in repeatedly as we generate tokens.

🔁 Decoder LSTM inference step
decoder_outputs, state_h, state_c = decoder_lstm(
    decoder_inputs, initial_state=decoder_states_inputs
)


Here:

decoder_inputs → The current input token (e.g., “<START>” at the first step)

decoder_states_inputs → The previous timestep’s states

The LSTM outputs:

decoder_outputs → The current output sequence (up to this step)

state_h, state_c → The new LSTM states (to feed into next step)

🔤 Output dense layer
decoder_outputs = decoder_dense(decoder_outputs)


Applies a dense (fully connected) layer with softmax activation to predict probabilities for each possible output token.

🧠 Define the full inference decoder model
decoder_model = Model(
    [decoder_inputs] + decoder_states_inputs,
    [decoder_outputs] + decoder_states
)


So now:

Inputs:

Current token (decoder_inputs)

Previous LSTM states (decoder_states_inputs)

Outputs:

Token probabilities (decoder_outputs)

New states (decoder_states)

🧩 Summary of inference workflow

At inference (testing) time:

Encode the input sentence using encoder_model → get [state_h, state_c].

Initialize decoder with a start token and those states.

Use decoder_model repeatedly:

Feed current token + previous states → get next token + next states.

Replace previous states with new ones.

Repeat until the model outputs <END> token or reaches max length.

'''
# نجرب نستخدم النموذج   
# Encoder model
encoder_model = Model(encoder_inputs, encoder_states)

# Decoder setup
decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

decoder_outputs, state_h, state_c = decoder_lstm(
    decoder_inputs, initial_state=decoder_states_inputs
)
decoder_states = [state_h, state_c]
decoder_outputs = decoder_dense(decoder_outputs)

decoder_model = Model(
    [decoder_inputs] + decoder_states_inputs,
    [decoder_outputs] + decoder_states
)


'''🔁 8. Create Helper Dictionaries for Decoding

Excellent question 👏

Let’s break this down carefully — this line is part of a Seq2Seq (sequence-to-sequence) model setup, usually for machine translation, text generation, or chatbots.

🔹 Context

Before these lines, you have something like:

input_token_index = dict((char, i) for i, char in enumerate(input_characters))
target_token_index = dict((char, i) for i, char in enumerate(target_characters))


That means:

input_token_index maps characters → numbers (for the encoder input).

target_token_index maps characters → numbers (for the decoder output).

Example:

input_token_index = {'a': 0, 'b': 1, 'c': 2}
target_token_index = {'x': 0, 'y': 1, 'z': 2}

🔹 Now the line you asked about:
reverse_input_char_index = dict((i, char) for char, i in input_token_index.items())
reverse_target_char_index = dict((i, char) for char, i in target_token_index.items())


This reverses the mapping:

Instead of char → index, now you have index → char.

Example result:

reverse_input_char_index = {0: 'a', 1: 'b', 2: 'c'}
reverse_target_char_index = {0: 'x', 1: 'y', 2: 'z'}

🔹 Why do we need this reversal?

During inference (prediction):

The model outputs numbers (predicted token indices).

To read or display the result (like "hello" or "bonjour"), you must decode those numbers back into characters.

So you’ll see code like this later:

sampled_token_index = np.argmax(output_tokens[0, -1, :])
sampled_char = reverse_target_char_index[sampled_token_index]


This line uses the reversed dictionary to convert the numeric prediction into the actual character or word.

🔹 In summary:
Purpose	Mapping	Used for
input_token_index	char ➜ index	Encoding (model input)
target_token_index	char ➜ index	Encoding decoder output
reverse_input_char_index	index ➜ char	Decoding input sequences for debugging
reverse_target_char_index	index ➜ char	Decoding model predictions
'''
reverse_input_char_index = dict((i, char) for char, i in input_token_index.items())
reverse_target_char_index = dict((i, char) for char, i in target_token_index.items())


'''
💬 9. Define the Translation Function

🧠 Function Overview

The decode_sequence() function is part of a Seq2Seq (Sequence-to-Sequence) model — typically used for tasks like machine translation, text summarization, or chatbots.

Its goal:

Given an input sequence (encoded sentence), generate the predicted output sequence (decoded sentence) one character (or token) at a time using the trained encoder–decoder LSTM.

🔹 Step 1: Encode the input sequence
states_value = encoder_model.predict(input_seq)


The encoder compresses the entire input sequence into two vectors:

state_h: the hidden state

state_c: the cell state

Together they represent the context of the input sentence.

These states are used to initialize the decoder — they act as the “memory” of the input.

🔹 Step 2: Initialize the target sequence
target_seq = np.zeros((1, 1, num_decoder_tokens))
target_seq[0, 0, target_token_index['\t']] = 1.0


The decoder needs a start token to begin generating output.
Here '\t' (tab character) is used as the start-of-sequence symbol.

The shape (1, 1, num_decoder_tokens) means:

1: one sentence at a time (batch size)

1: one time step (we feed one token each loop)

num_decoder_tokens: vocabulary size for the output

So this creates a one-hot encoded vector representing the start character.

🔹 Step 3: Initialize the decoded sentence
decoded_sentence = ''


This empty string will store the characters (tokens) the decoder predicts — our final translated/generated sentence.

🔹 Step 4: Iteratively generate tokens
while True:


Now we repeatedly:

Feed the current input token (target_seq)

Get the next predicted character

Update the decoder’s state

Stop when we reach the end character or max length

🔹 Step 5: Predict next token
output_tokens, h, c = decoder_model.predict([target_seq] + states_value)


decoder_model takes:

the previous token (e.g. start token first, then next predicted token)

the previous LSTM states (states_value)

It returns:

output_tokens: probabilities of each possible next character

h, c: updated hidden and cell states (for next step)

🔹 Step 6: Get the predicted character
sampled_token_index = np.argmax(output_tokens[0, -1, :])
sampled_char = reverse_target_char_index[sampled_token_index]
decoded_sentence += sampled_char


np.argmax() picks the character with the highest probability.

reverse_target_char_index converts token index → actual character.

Then we append that character to our growing output sentence.

🔹 Step 7: Check stopping condition
if sampled_char == '\n' or len(decoded_sentence) > max_decoder_seq_length:
    break


'\n' is the end-of-sequence token.

We also stop if the decoded sentence becomes too long (safety limit).

🔹 Step 8: Prepare next input and update states
target_seq = np.zeros((1, 1, num_decoder_tokens))
target_seq[0, 0, sampled_token_index] = 1.0
states_value = [h, c]


The token we just predicted becomes the next input.

The decoder’s new internal states (h, c) are used for the next step.

This way, the decoder "remembers" what it has generated so far.

🔹 Step 9: Return the final result
return decoded_sentence


When the loop finishes, we return the entire predicted sequence.

💬 Example

If we trained a model to translate English → French,
and input_seq encodes "hello", the function might generate:

Input: "hello"
Output: "bonjour"

⚙️ Summary of Key Concepts
Step	What Happens	Purpose
1	Encode input	Get the context of input sequence
2	Start target sequence with '\t'	Signal to decoder to start
3	Predict next token repeatedly	Generate output one character at a time
4	Update decoder states	Maintain context across timesteps
5	Stop at '\n'	End of sentence
'''
def decode_sequence(input_seq):
    # Encode input
    states_value = encoder_model.predict(input_seq)

    # Create target sequence with start character
    target_seq = np.zeros((1, 1, num_decoder_tokens))
    target_seq[0, 0, target_token_index['\t']] = 1.0

    decoded_sentence = ''
    while True:
        output_tokens, h, c = decoder_model.predict([target_seq] + states_value)
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_char = reverse_target_char_index[sampled_token_index]
        decoded_sentence += sampled_char

        if sampled_char == '\n' or len(decoded_sentence) > max_decoder_seq_length:
            break

        # Update target sequence
        target_seq = np.zeros((1, 1, num_decoder_tokens))
        target_seq[0, 0, sampled_token_index] = 1.0

        # Update states
        states_value = [h, c]

    return decoded_sentence


'''Absolutely ✅ — this step tests your trained Seq2Seq model to see how well it translates or reconstructs text.

Let’s break it down line by line 👇

🔹 Code
for seq_index in range(3):
    input_seq = encoder_input_data[seq_index: seq_index + 1]
    decoded_sentence = decode_sequence(input_seq)
    print("Input:", input_texts[seq_index])
    print("Predicted translation:", decoded_sentence)

🧠 Concept Overview

You’ve already trained your encoder–decoder (Seq2Seq) model.

Now, you want to test it on a few examples to see how it performs.

This loop takes 3 sample input sequences (the first three) and runs them through the trained model to generate translations (or predictions).

🔍 Line-by-Line Explanation
1️⃣ for seq_index in range(3):

👉 Loop through the first 3 examples in your dataset.
You can change 3 to any number — it just controls how many samples you test.

2️⃣ input_seq = encoder_input_data[seq_index: seq_index + 1]

👉 This picks one sequence (the input sentence) from your preprocessed data.

encoder_input_data is your encoder input matrix — a 3D NumPy array of shape:

(num_samples, max_encoder_seq_length, num_encoder_tokens)


The slice [seq_index: seq_index + 1] keeps the batch dimension (shape (1, …)),
because the model expects a batch of samples, even if it’s just one.

📦 Example:
If seq_index = 0,
input_seq = encoder_input_data[0:1] → returns the first sample in a shape like (1, 10, 50).

3️⃣ decoded_sentence = decode_sequence(input_seq)

👉 This line actually runs the trained model to predict the translation or output sequence.

decode_sequence() is a helper function you defined earlier.

It uses:

The encoder model to get the internal states.

The decoder model to generate tokens one by one until it reaches the end character ('\n').

🧩 So it returns a string — the model’s predicted translation (e.g., from French → English).

4️⃣ print("Input:", input_texts[seq_index])

👉 Prints the original input sentence (before encoding).
This helps you compare the model’s output with the real input.

5️⃣ print("Predicted translation:", decoded_sentence)

👉 Prints the model’s generated output, so you can see how well it performs.

💡 Example Output
Input: bonjour
Predicted translation: hello

Input: comment ça va ?
Predicted translation: how are you ?

Input: je t'aime
Predicted translation: i love you'''
for seq_index in range(3):
    input_seq = encoder_input_data[seq_index: seq_index + 1]
    decoded_sentence = decode_sequence(input_seq)
    print("Input:", input_texts[seq_index])
    print("Predicted translation:", decoded_sentence)




