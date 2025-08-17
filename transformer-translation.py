# -*- coding: utf-8 -*-
"""
Implementação simplificada do modelo Transformer para tradução de Português para Inglês,
baseado no tutorial do TensorFlow.
"""

# ==============================================================================
# 1. IMPORTAÇÕES E CONFIGURAÇÃO
# ==============================================================================
import logging
import time

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_text

# Suprime logs excessivos do TensorFlow
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# ==============================================================================
# 2. HIPERPARÂMETROS DO MODELO E TREINAMENTO
# ==============================================================================
# Hiperparâmetros do modelo simplificado para treinamento rápido
NUM_LAYERS = 2
D_MODEL = 64
DFF = 256
NUM_HEADS = 4
DROPOUT_RATE = 0.1

# Hiperparâmetros do pipeline de dados e treinamento
BUFFER_SIZE = 20000
BATCH_SIZE = 64
MAX_TOKENS = 128
EPOCHS = 5


# ==============================================================================
# 3. PIPELINE DE DADOS
# ==============================================================================

print("Passo 1: Carregando dataset TED HRLR (pt-en)...")
examples, metadata = tfds.load('ted_hrlr_translate/pt_to_en',
                               with_info=True,
                               as_supervised=True)

import os
import requests
import zipfile

print("Passo 2: Baixando e carregando tokenizadores pré-treinados...")
model_name = 'ted_hrlr_translate_pt_en_converter'
url = f'https://storage.googleapis.com/download.tensorflow.org/models/{model_name}.zip'
zip_path = f'{model_name}.zip'

# Baixa o arquivo se ele não existir
if not os.path.exists(zip_path):
    print(f"Baixando {url}...")
    r = requests.get(url, stream=True)
    with open(zip_path, 'wb') as f:
        for chunk in r.iter_content(chunk_size=1024):
            if chunk:
                f.write(chunk)
    print("Download concluído.")

# Descompacta o arquivo
print(f"Descompactando {zip_path}...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall('.')
print("Descompactação concluída.")

# Agora, o carregamento funcionará
tokenizers = tf.saved_model.load(model_name)
print("Tokenizadores carregados com sucesso!")

def prepare_batch(pt, en):
    """
    Prepara um lote de dados para treinamento, tokenizando, cortando,
    e criando os pares de entrada/saída para o decoder.
    """
    pt = tokenizers.pt.tokenize(pt)      # Saída é RaggedTensor
    pt = pt[:, :MAX_TOKENS]              # Limita o comprimento
    pt = pt.to_tensor()                  # Converte para Tensor denso com padding 0

    en = tokenizers.en.tokenize(en)
    en = en[:, :(MAX_TOKENS+1)]
    en_inputs = en[:, :-1].to_tensor()  # Remove o token [END] para a entrada
    en_labels = en[:, 1:].to_tensor()   # Remove o token [START] para os rótulos

    return (pt, en_inputs), en_labels

def make_batches(ds):
    """Cria lotes de dados a partir de um dataset."""
    return (
      ds
      .shuffle(BUFFER_SIZE)
      .batch(BATCH_SIZE)
      .map(prepare_batch, tf.data.AUTOTUNE)
      .prefetch(buffer_size=tf.data.AUTOTUNE))

train_batches = make_batches(train_examples)
val_batches = make_batches(val_examples)

# ==============================================================================
# 4. COMPONENTES DO MODELO TRANSFORMER
# ==============================================================================

def positional_encoding(length, depth):
    depth = depth/2
    positions = np.arange(length)[:, np.newaxis]     # (seq, 1)
    depths = np.arange(depth)[np.newaxis, :]/depth   # (1, depth)
    angle_rates = 1 / (10000**depths)         # (1, depth)
    angle_rads = positions * angle_rates      # (pos, depth)

    pos_encoding = np.concatenate(
      [np.sin(angle_rads), np.cos(angle_rads)],
      axis=-1)
    return tf.cast(pos_encoding, dtype=tf.float32)

class PositionalEmbedding(tf.keras.layers.Layer):
    """Camada que soma o embedding do token com o positional encoding."""
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.d_model = d_model
        self.embedding = tf.keras.layers.Embedding(vocab_size, d_model, mask_zero=True)
        self.pos_encoding = positional_encoding(length=2048, depth=d_model)

    def compute_mask(self, *args, **kwargs):
        return self.embedding.compute_mask(*args, **kwargs)

    def call(self, x):
        length = tf.shape(x)[1]
        x = self.embedding(x)
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x = x + self.pos_encoding[tf.newaxis, :length, :]
        return x

# --- Camadas de Atenção ---

class BaseAttention(tf.keras.layers.Layer):
    """Classe base para as camadas de atenção."""
    def __init__(self, **kwargs):
        super().__init__()
        self.mha = tf.keras.layers.MultiHeadAttention(**kwargs)
        self.layernorm = tf.keras.layers.LayerNormalization()
        self.add = tf.keras.layers.Add()

class GlobalSelfAttention(BaseAttention):
    """Camada de auto-atenção global para o Encoder."""
    def call(self, x):
        attn_output = self.mha(
            query=x,
            value=x,
            key=x)
        x = self.add([x, attn_output])
        x = self.layernorm(x)
        return x

class CausalSelfAttention(BaseAttention):
    """Camada de auto-atenção causal para o Decoder."""
    def call(self, x):
        attn_output = self.mha(
            query=x,
            value=x,
            key=x,
            use_causal_mask=True)
        x = self.add([x, attn_output])
        x = self.layernorm(x)
        return x

class CrossAttention(BaseAttention):
    """Camada de atenção cruzada (Encoder-Decoder)."""
    def call(self, x, context):
        attn_output, attn_scores = self.mha(
            query=x,
            key=context,
            value=context,
            return_attention_scores=True)
        self.last_attn_scores = attn_scores
        x = self.add([x, attn_output])
        x = self.layernorm(x)
        return x

# --- Rede Feed Forward ---

class FeedForward(tf.keras.layers.Layer):
    """Rede Feed Forward com duas camadas densas."""
    def __init__(self, d_model, dff, dropout_rate=0.1):
        super().__init__()
        self.seq = tf.keras.Sequential([
          tf.keras.layers.Dense(dff, activation='relu'),
          tf.keras.layers.Dense(d_model),
          tf.keras.layers.Dropout(dropout_rate)
        ])
        self.add = tf.keras.layers.Add()
        self.layer_norm = tf.keras.layers.LayerNormalization()

    def call(self, x):
        x = self.add([x, self.seq(x)])
        x = self.layer_norm(x)
        return x

# --- Camadas do Encoder e Decoder ---

class EncoderLayer(tf.keras.layers.Layer):
    """Uma camada do Encoder, com auto-atenção e feed forward."""
    def __init__(self,*, d_model, num_heads, dff, dropout_rate=0.1):
        super().__init__()
        self.self_attention = GlobalSelfAttention(
            num_heads=num_heads,
            key_dim=d_model,
            dropout=dropout_rate)
        self.ffn = FeedForward(d_model, dff)

    def call(self, x):
        x = self.self_attention(x)
        x = self.ffn(x)
        return x

class DecoderLayer(tf.keras.layers.Layer):
    """Uma camada do Decoder, com atenção causal, cruzada e feed forward."""
    def __init__(self, *, d_model, num_heads, dff, dropout_rate=0.1):
        super(DecoderLayer, self).__init__()
        self.causal_self_attention = CausalSelfAttention(
            num_heads=num_heads,
            key_dim=d_model,
            dropout=dropout_rate)
        self.cross_attention = CrossAttention(
            num_heads=num_heads,
            key_dim=d_model,
            dropout=dropout_rate)
        self.ffn = FeedForward(d_model, dff)

    def call(self, x, context):
        x = self.causal_self_attention(x=x)
        x = self.cross_attention(x=x, context=context)
        self.last_attn_scores = self.cross_attention.last_attn_scores
        x = self.ffn(x)
        return x

# --- Encoder e Decoder Completos ---

class Encoder(tf.keras.layers.Layer):
    """O Encoder completo, com embedding e um stack de EncoderLayers."""
    def __init__(self, *, num_layers, d_model, num_heads,
               dff, vocab_size, dropout_rate=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.pos_embedding = PositionalEmbedding(
            vocab_size=vocab_size, d_model=d_model)
        self.enc_layers = [
            EncoderLayer(d_model=d_model, num_heads=num_heads,
                         dff=dff, dropout_rate=dropout_rate)
            for _ in range(num_layers)]
        self.dropout = tf.keras.layers.Dropout(dropout_rate)

    def call(self, x):
        x = self.pos_embedding(x)
        x = self.dropout(x)
        for i in range(self.num_layers):
          x = self.enc_layers[i](x)
        return x

class Decoder(tf.keras.layers.Layer):
    """O Decoder completo, com embedding e um stack de DecoderLayers."""
    def __init__(self, *, num_layers, d_model, num_heads, dff, vocab_size,
               dropout_rate=0.1):
        super(Decoder, self).__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.pos_embedding = PositionalEmbedding(vocab_size=vocab_size,
                                             d_model=d_model)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.dec_layers = [
            DecoderLayer(d_model=d_model, num_heads=num_heads,
                         dff=dff, dropout_rate=dropout_rate)
            for _ in range(num_layers)]
        self.last_attn_scores = None

    def call(self, x, context):
        x = self.pos_embedding(x)
        x = self.dropout(x)
        for i in range(self.num_layers):
          x  = self.dec_layers[i](x, context)
        self.last_attn_scores = self.dec_layers[-1].last_attn_scores
        return x

# ==============================================================================
# 5. MODELO TRANSFORMER COMPLETO
# ==============================================================================

class Transformer(tf.keras.Model):
    """Modelo Transformer que combina Encoder, Decoder e uma camada linear final."""
    def __init__(self, *, num_layers, d_model, num_heads, dff,
               input_vocab_size, target_vocab_size, dropout_rate=0.1):
        super().__init__()
        self.encoder = Encoder(num_layers=num_layers, d_model=d_model,
                               num_heads=num_heads, dff=dff,
                               vocab_size=input_vocab_size,
                               dropout_rate=dropout_rate)

        self.decoder = Decoder(num_layers=num_layers, d_model=d_model,
                               num_heads=num_heads, dff=dff,
                               vocab_size=target_vocab_size,
                               dropout_rate=dropout_rate)

        self.final_layer = tf.keras.layers.Dense(target_vocab_size)

    def call(self, inputs):
        context, x  = inputs
        context = self.encoder(context)
        x = self.decoder(x, context)
        logits = self.final_layer(x)
        try:
          del logits._keras_mask
        except AttributeError:
          pass
        return logits


# ==============================================================================
# 6. CONFIGURAÇÃO DO TREINAMENTO (OTIMIZADOR, LOSS, MÉTRICAS)
# ==============================================================================

class CustomSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Agendador de taxa de aprendizado customizado conforme o paper."""
    def __init__(self, d_model, warmup_steps=4000):
        super().__init__()
        self.d_model = d_model
        self.d_model = tf.cast(self.d_model, tf.float32)
        self.warmup_steps = warmup_steps

    def __call__(self, step):
        step = tf.cast(step, dtype=tf.float32)
        arg1 = tf.math.rsqrt(step)
        arg2 = step * (self.warmup_steps ** -1.5)
        return tf.math.rsqrt(self.d_model) * tf.math.minimum(arg1, arg2)

def masked_loss(label, pred):
    """Calcula a loss ignorando os tokens de padding."""
    mask = label != 0
    loss_object = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction='none')
    loss = loss_object(label, pred)
    mask = tf.cast(mask, dtype=loss.dtype)
    loss *= mask
    loss = tf.reduce_sum(loss)/tf.reduce_sum(mask)
    return loss

def masked_accuracy(label, pred):
    """Calcula a acurácia ignorando os tokens de padding."""
    pred = tf.argmax(pred, axis=2)
    label = tf.cast(label, pred.dtype)
    match = label == pred
    mask = label != 0
    match = match & mask
    match = tf.cast(match, dtype=tf.float32)
    mask = tf.cast(mask, dtype=tf.float32)
    return tf.reduce_sum(match)/tf.reduce_sum(mask)


# ==============================================================================
# 7. EXECUÇÃO PRINCIPAL
# ==============================================================================

if __name__ == "__main__":
    print("Passo 3: Instanciando o modelo Transformer simplificado...")
    transformer = Transformer(
        num_layers=NUM_LAYERS,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        dff=DFF,
        input_vocab_size=tokenizers.pt.get_vocab_size().numpy(),
        target_vocab_size=tokenizers.en.get_vocab_size().numpy(),
        dropout_rate=DROPOUT_RATE)

    print("Passo 4: Configurando o otimizador e compilando o modelo...")
    learning_rate = CustomSchedule(D_MODEL)
    optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=0.9, beta_2=0.98,
                                     epsilon=1e-9)

    transformer.compile(
        loss=masked_loss,
        optimizer=optimizer,
        metrics=[masked_accuracy])

    print(f"\nPasso 5: Iniciando o treinamento por {EPOCHS} épocas...")
    start_time = time.time()
    transformer.fit(train_batches,
                    epochs=EPOCHS,
                    validation_data=val_batches)
    end_time = time.time()
    print(f"\nTreinamento concluído em {((end_time - start_time) / 60):.2f} minutos.")

    # Exemplo de tradução simples (inferência greedy)
    print("\nPasso 6: Testando o modelo treinado com uma frase de exemplo...")
    sentence = 'este é um problema que temos que resolver.'
    print(f"Frase em Português: {sentence}")

    # Tokeniza a entrada
    encoder_input = tokenizers.pt.tokenize([sentence]).to_tensor()

    # Inicializa a saída com o token [START]
    start_end = tokenizers.en.tokenize([''])[0]
    start = start_end[0][tf.newaxis]
    end = start_end[1][tf.newaxis]
    output_array = tf.TensorArray(dtype=tf.int64, size=0, dynamic_size=True)
    output_array = output_array.write(0, start)

    for i in range(MAX_TOKENS):
        output = tf.transpose(output_array.stack())
        predictions = transformer([encoder_input, output], training=False)
        predictions = predictions[:, -1:, :]  # Pega o último token
        predicted_id = tf.argmax(predictions, axis=-1)
        output_array = output_array.write(i + 1, predicted_id[0])
        if predicted_id == end:
            break

    output = tf.transpose(output_array.stack())
    text = tokenizers.en.detokenize(output)[0]
    
    print(f"Tradução em Inglês: {text.numpy().decode('utf-8')}")
    print("\nScript finalizado.")