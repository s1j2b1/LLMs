

import numpy as np  # لاحقًا سنستخدمه لإنشاء مصفوفات 3D 
# هو محرك التعلم العميق مسؤول عن التدريب الحسابات التدرج 
import tensorflow as tf

# ليش Model وليس Sequential   
# لأن النموذج عندنا Encoder & Decoder أكثر من مدخل (Input) أكثر من مخرج 
from keras.models import Model 

# Input → مدخلات النموذج 
# LSTM → الشبكة التي تتعلم التسلسل 
# Dense → تحويل الناتج إلى احتمالات 
from keras.layers import Input, LSTM, Dense

input_texts = ["hi", "hello", "how are you"]   # تدخل على Encoder 
target_texts = ["هلا", "مرحبا", "كيف حالك"]    # المخرجات المطلوبة 

# يظيف العلامات اشان يفهم النموذج من وين يبدا و وين ينتهي التوليد
# EOS BOS باسم LLMs نفس الفكرة موجودة في ⚠️
target_texts = ['\t' + txt + '\n' for txt in target_texts]
print('target_texts\n',target_texts)

print('input_texts\n',input_texts)

x= "".join(input_texts)
print('x\n',x)

y= set(x)
print('y\n',y)

z= list(y)
print('z\n',z)

s= sorted(z)
print('s\n',s)

input_characters = sorted(list(set("".join(input_texts))))
print('input_characters\n',input_characters)


target_characters = sorted(list(set("".join(target_texts))))

# الشبكات العصبية تحتاج طول ثابت و الجمل تختلف في الطول 
# نحدد أطول جملة ونستخدمها كأساس
num_encoder_tokens = len(input_characters)
print('num_encoder_tokens\n',num_encoder_tokens)

num_decoder_tokens = len(target_characters)
max_encoder_seq_length = max(len(txt) for txt in input_texts)
max_decoder_seq_length = max(len(txt) for txt in target_texts)
print('max_encoder_seq_length\n',max_encoder_seq_length)

print("Input tokens:", num_encoder_tokens)
print("Output tokens:", num_decoder_tokens)

# ---------------------------------------------------

# يحوّل كل حرف إلى رقم
input_token_index = dict([(char, i) for i, char in enumerate(input_characters)])
target_token_index = dict([(char, i) for i, char in enumerate(target_characters)])
print("input_token_index\n", input_token_index)

# (3D Tensors) إنشاء مصفوفات البيانات 
# عدد الجمل , طول أطول جملة , عدد الحروف الممكنة
encoder_input_data = np.zeros((len(input_texts), max_encoder_seq_length, num_encoder_tokens), dtype="float32")
# \tيبدأ بـ Decoderمدخلات الـ 
decoder_input_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype="float32")
# الشيء اللي النموذج لازم يتعلم يتنبأ فيه
decoder_target_data = np.zeros((len(input_texts), max_decoder_seq_length, num_decoder_tokens), dtype="float32")
print("encoder_input_data\n", encoder_input_data)
print("decoder_input_data\n", decoder_input_data)
print("decoder_target_data\n", decoder_target_data)


# (One-Hot Encoding) تعبئة المصفوفات
# نلف على كل زوج جملة إدخال جملة إخراج 
# (sample index) رقم العينة = i
for i, (input_text, target_text) in enumerate(zip(input_texts, target_texts)):

    # t = الزمن (time step)
    # char = الحرف الحالي
    for t, char in enumerate(input_text):
        # فعّل خانة الحرف الحالي t في الزمن i في العينة رقم
        # hi مثال كلمة 
        # h → [0,0,0,1,0,0,...]
        # i → [0,0,0,0,1,0,...]
        encoder_input_data[i, t, input_token_index[char]] = 1.0
    for t, char in enumerate(target_text):
        decoder_input_data[i, t, target_token_index[char]] = 1.0
        if t > 0:  # لا نطلب من النموذج يتنبأ به \t أول رمز
            # يزحزح المخرج خطوة للخلف
            decoder_target_data[i, t - 1, target_token_index[char]] = 1.0

# حجم الذاكرة كل ما كبر قدرة تمثيل أعلى LSTM عدد الخلايا داخل 
latent_dim = 256  # LSTM hidden units

# Encoder
# state_c => الحالة الحالية
# state_h => الحالة السابقة ايش كان عندي
# لان الطول متغير None
encoder_inputs = Input(shape=(None, num_encoder_tokens))

# نريد الحالة النهائية فقط
encoder_lstm = LSTM(latent_dim, return_state=True) 
encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)
encoder_states = [state_h, state_c]  # ملخص الجملة كاملة

# Decoder
# يدخل الأحرف السابقة
decoder_inputs = Input(shape=(None, num_decoder_tokens))

# نحتاج مخرجات كل خطوة زمنية
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)

# نبدأ التوليد
decoder_outputs, _, _ = decoder_lstm(decoder_inputs, initial_state=encoder_states)

# تحويل الإخراج إلى احتمالات لكل حرف
decoder_dense = Dense(num_decoder_tokens, activation='softmax')

# الآن نعرف أي حرف هو الأكثر احتمالًا
decoder_outputs = decoder_dense(decoder_outputs)

# # Combined model
# النموذج الكامل يأخذ المدخل المخرج السابق ويعطي الحرف التالي
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

# التجميع والتجهيز 
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',  # كل خطوة = تصنيف حرف واحد من عدة احتمالات
    metrics=['accuracy'])

model.summary()  # يعرض الطبقات عدد البراميترات

# ------------------------------------------------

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
# نجرب نستخدم النموذج   

# Encoder model
# state_h & state_c هذا نموذج مستقل يأخذ الجملة الإنجليزية ويرجع 
encoder_model = Model(encoder_inputs, encoder_states)
print("encoder_model\n", encoder_model)

# Decoder setup
# (h) مدخل للحالة القصيرة 
decoder_state_input_h = Input(shape=(latent_dim,))
# (h) مدخل للحالة القصيرة 
decoder_state_input_c = Input(shape=(latent_dim,))
# فقط تجميع 
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

decoder_outputs, state_h, state_c = decoder_lstm(
    decoder_inputs, initial_state=decoder_states_inputs
)
decoder_states = [state_h, state_c]
# تحويل القيم إلى احتمالات أحرف
decoder_outputs = decoder_dense(decoder_outputs)

decoder_model = Model(
    [decoder_inputs] + decoder_states_inputs,
    [decoder_outputs] + decoder_states
)

reverse_input_char_index = dict((i, char) for char, i in input_token_index.items())
reverse_target_char_index = dict((i, char) for char, i in target_token_index.items())

# -----------------------------------------

# الدالة وظيفتها تأخذ جملة إنجليزية وتولد الترجمة حرف حرف  
def decode_sequence(input_seq):
    # Encode input
    # state_h & state_c يخرج Encoderندخل الجملة للـ
    states_value = encoder_model.predict(input_seq)

    # Create target sequence with start character
    # لأننا نولد حرف واحد فقط في كل مرة
    target_seq = np.zeros((1, 1, num_decoder_tokens))
    target_seq[0, 0, target_token_index['\t']] = 1.0  # نبدأ التوليد

    decoded_sentence = ''  # متغير لتجميع الناتج النهائي
    # \n لا نعرف طول الجملة مسبقًا نكسرها عند رمز النهاية 
    while True:
        output_tokens, h, c = decoder_model.predict([target_seq] + states_value)
        # نأخذ أعلى احتمال
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        # تحويل رقم → حرف
        sampled_char = reverse_target_char_index[sampled_token_index]
        decoded_sentence += sampled_char  # نضيف الحرف للناتج

        # شروط التوقف
        if sampled_char == '\n' or len(decoded_sentence) > max_decoder_seq_length:
            break

        # Update target sequence
        # نعيد تهيئة الإدخال
        target_seq = np.zeros((1, 1, num_decoder_tokens))
        # Autoregressive Generation
        # الحرف الذي تنبأنا به يصبح مدخل الخطوة التالية
        target_seq[0, 0, sampled_token_index] = 1.0

        # Update states
        # الذاكرة الجديدة تستخدم في التنبؤ القادم
        states_value = [h, c]

    return decoded_sentence

# نجرّب على 3 جمل
for seq_index in range(3):
    # نحافظ على البعد الثلاثي
    input_seq = encoder_input_data[seq_index: seq_index + 1]
    # نترجمها فعليًا
    decoded_sentence = decode_sequence(input_seq)
    # نعرض النتيجة
    print("Input:", input_texts[seq_index])
    print("Predicted translation:", decoded_sentence)





