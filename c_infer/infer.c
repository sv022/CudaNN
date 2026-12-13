#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define INPUT_SIZE (3 * 20 * 20)
#define WEIGHT_COUNT 38817

#ifndef PLANES_FUSED
#define PLANES_FUSED 0
#endif

#if PLANES_FUSED != 0 && PLANES_FUSED != 1
#error PLANES_FUSED must be 0 or 1
#endif

enum
{
    CONV1_WEIGHTS = 0,
    CONV1_BIASES = CONV1_WEIGHTS + 64 * 3 * 3 * 3,
    CONV2_WEIGHTS = CONV1_BIASES + 64,
    CONV2_BIASES = CONV2_WEIGHTS + 32 * 64 * 3 * 3,
    DENSE1_WEIGHTS = CONV2_BIASES + 32,
    DENSE1_BIASES = DENSE1_WEIGHTS + 288 * 64,
    DENSE2_WEIGHTS = DENSE1_BIASES + 64,
    DENSE2_BIASES = DENSE2_WEIGHTS + 64
};

typedef char weight_layout_matches_count[DENSE2_BIASES + 1 == WEIGHT_COUNT ? 1 : -1];

typedef struct QuantLayer
{
    const int8_t *values;
    const float *scales;
    const float *biases;
} QuantLayer;

static float *weights;
static uint8_t *quantized_weights;
static float *rank_output;
static unsigned rank;
static unsigned weight_count;
static unsigned quantized_bytes;
static QuantLayer qconv1, qconv2, qdense1, qdense1_right, qdense2;
static float input[INPUT_SIZE];
#if !PLANES_FUSED
static float conv1_output[64 * 18 * 18];
static float conv2_output[32 * 7 * 7];
#endif
static float pool1_output[64 * 9 * 9];
static float pool2_output[32 * 3 * 3];
static float dense1_output[64];
static uint8_t pixels[INPUT_SIZE];

static int read_u16(FILE *file, unsigned *value)
{
    int lo = fgetc(file);
    int hi = fgetc(file);
    if (lo == EOF || hi == EOF) return -1;
    *value = (unsigned)lo | ((unsigned)hi << 8);
    return 0;
}

static int read_u32(FILE *file, unsigned *value)
{
    unsigned lo, hi;
    if (read_u16(file, &lo) || read_u16(file, &hi)) return -1;
    *value = lo | (hi << 16);
    return 0;
}

static unsigned expected_quantized_bytes(unsigned model_rank)
{
    unsigned values = 1728 + 18432 + 64 +
                      (model_rank ? model_rank * (288 + 64) : 288 * 64);
    unsigned scales = 64 + 32 + 1 +
                      (model_rank ? model_rank + 64 : 64);
    unsigned biases = 64 + 32 + 64 + 1;
    return values + (scales + biases) * sizeof(float);
}

static void assign_quant_layer(QuantLayer *layer, const uint8_t **cursor,
                               unsigned value_count, unsigned output_count,
                               int has_bias)
{
    layer->values = (const int8_t*)*cursor;
    *cursor += value_count;
    layer->scales = (const float*)*cursor;
    *cursor += (size_t)output_count * sizeof(float);
    layer->biases = has_bias ? (const float*)*cursor : NULL;
    if (has_bias) *cursor += (size_t)output_count * sizeof(float);
}

static int check_quant_layer(const QuantLayer *layer, unsigned value_count,
                             unsigned output_count)
{
    for (unsigned i = 0; i < value_count; ++i)
    {
        if (layer->values[i] == -128) return -1;
    }
    for (unsigned i = 0; i < output_count; ++i)
    {
        if (!isfinite(layer->scales[i]) || layer->scales[i] <= 0.0f ||
            (layer->biases && !isfinite(layer->biases[i]))) return -1;
    }
    return 0;
}

static int parse_quantized_weights(void)
{
    const uint8_t *cursor = quantized_weights;

    assign_quant_layer(&qconv1, &cursor, 1728, 64, 1);
    assign_quant_layer(&qconv2, &cursor, 18432, 32, 1);
    if (rank)
    {
        assign_quant_layer(&qdense1, &cursor, 288 * rank, rank, 0);
        assign_quant_layer(&qdense1_right, &cursor, rank * 64, 64, 1);
    }
    else assign_quant_layer(&qdense1, &cursor, 288 * 64, 64, 1);
    assign_quant_layer(&qdense2, &cursor, 64, 1, 1);

    if (cursor != quantized_weights + quantized_bytes ||
        check_quant_layer(&qconv1, 1728, 64) ||
        check_quant_layer(&qconv2, 18432, 32) ||
        check_quant_layer(&qdense1, rank ? 288 * rank : 288 * 64,
                          rank ? rank : 64) ||
        (rank && check_quant_layer(&qdense1_right, rank * 64, 64)) ||
        check_quant_layer(&qdense2, 64, 1)) return -1;
    return 0;
}

static int load_weights(FILE *file)
{
    char magic[4];
    unsigned count;

    if (fread(magic, 1, 4, file) != 4) return -1;
    if (memcmp(magic, "PNW1", 4) == 0)
    {
        rank = 0;
        if (read_u32(file, &count) || count != WEIGHT_COUNT) return -1;
    }
    else if (memcmp(magic, "PNW2", 4) == 0)
    {
        if (read_u32(file, &rank) || read_u32(file, &count) ||
            rank < 1 || rank > 64 ||
            count != DENSE1_WEIGHTS + rank * (288 + 64) +
                     (WEIGHT_COUNT - DENSE1_BIASES)) return -1;
    }
    else if (memcmp(magic, "PNW3", 4) == 0)
    {
        if (read_u32(file, &rank) || read_u32(file, &count) ||
            rank > 64 || count != expected_quantized_bytes(rank)) return -1;

        quantized_bytes = count;
        quantized_weights = (uint8_t*)malloc(count);
        if (rank) rank_output = (float*)malloc((size_t)rank * sizeof(float));
        if (!quantized_weights || (rank && !rank_output) ||
            fread(quantized_weights, 1, count, file) != count ||
            fgetc(file) != EOF) return -1;
        return parse_quantized_weights();
    }
    else return -1;

    weight_count = count;
    weights = (float*)malloc((size_t)count * sizeof(float));
    if (rank) rank_output = (float*)malloc((size_t)rank * sizeof(float));
    if (!weights || (rank && !rank_output) ||
        fread(weights, sizeof(float), count, file) != count ||
        fgetc(file) != EOF) return -1;

    for (unsigned i = 0; i < count; ++i)
    {
        if (!isfinite(weights[i])) return -1;
    }
    return 0;
}

static int read_dataset_header(FILE *file, unsigned *count)
{
    char magic[4];
    unsigned width, height, labels;
    int version, channels;

    if (fread(magic, 1, 4, file) != 4 || memcmp(magic, "IMGS", 4) != 0) return -1;
    version = fgetc(file);
    if (read_u16(file, &width) || read_u16(file, &height)) return -1;
    channels = fgetc(file);
    if (read_u16(file, &labels) || version != 2 || channels != 3 ||
        width != 20 || height != 20 || labels != 2) return -1;

    for (unsigned i = 0; i < labels; ++i)
    {
        unsigned length;
        if (read_u16(file, &length) || fseek(file, (long)length, SEEK_CUR)) return -1;
    }
    return read_u32(file, count);
}

static float quant_conv_at(const float *source, const QuantLayer *layer,
                           int filter, int y, int x,
                           int channels, int height, int width)
{
    float sum = 0.0f;

    for (int c = 0; c < channels; ++c)
    {
        int input_off = c * height * width;
        int kernel_off = filter * channels * 9 + c * 9;

        for (int u = 0; u < 3; ++u)
        {
            for (int v = 0; v < 3; ++v)
            {
                float value = source[input_off + (y + u) * width + x + v];
                sum += value * (float)layer->values[kernel_off + u * 3 + v];
            }
        }
    }
    return sum * layer->scales[filter] + layer->biases[filter];
}

#if !PLANES_FUSED
static void conv3_valid(const float *source, const float *kernel,
                        const float *bias, float *target,
                        int channels, int height, int width, int filters)
{
    int out_height = height - 2;
    int out_width = width - 2;

    for (int n = 0; n < filters; ++n)
    {
        for (int y = 0; y < out_height; ++y)
        {
            for (int x = 0; x < out_width; ++x)
            {
                float sum = bias[n];

                for (int c = 0; c < channels; ++c)
                {
                    int input_off = c * height * width;
                    int kernel_off = n * channels * 9 + c * 9;

                    for (int u = 0; u < 3; ++u)
                    {
                        for (int v = 0; v < 3; ++v)
                        {
                            float value = source[input_off + (y + u) * width + x + v];
                            sum += value * kernel[kernel_off + u * 3 + v];
                        }
                    }
                }

                target[n * out_height * out_width + y * out_width + x] = sum;
            }
        }
    }
}

static void conv3_valid_quant(const float *source, const QuantLayer *layer,
                              float *target, int channels, int height,
                              int width, int filters)
{
    int out_height = height - 2;
    int out_width = width - 2;

    for (int n = 0; n < filters; ++n)
    {
        for (int y = 0; y < out_height; ++y)
        {
            for (int x = 0; x < out_width; ++x)
            {
                target[n * out_height * out_width + y * out_width + x] =
                    quant_conv_at(source, layer, n, y, x, channels, height, width);
            }
        }
    }
}

static void pool2(const float *source, float *target,
                  int channels, int height, int width)
{
    int out_height = height / 2;
    int out_width = width / 2;

    for (int c = 0; c < channels; ++c)
    {
        for (int y = 0; y < out_height; ++y)
        {
            for (int x = 0; x < out_width; ++x)
            {
                int base = c * height * width + 2 * y * width + 2 * x;
                float maximum = source[base];

                for (int u = 0; u < 2; ++u)
                {
                    for (int v = 0; v < 2; ++v)
                    {
                        float value = source[base + u * width + v];
                        if (value > maximum) maximum = value;
                    }
                }

                target[c * out_height * out_width + y * out_width + x] = maximum;
            }
        }
    }
}
#else
static void conv3_relu_pool2(const float *source, const float *kernel,
                             const float *bias, float *target,
                             int channels, int height, int width, int filters)
{
    int out_height = (height - 2) / 2;
    int out_width = (width - 2) / 2;

    for (int n = 0; n < filters; ++n)
    {
        for (int y = 0; y < out_height; ++y)
        {
            for (int x = 0; x < out_width; ++x)
            {
                float maximum = 0.0f;

                for (int py = 0; py < 2; ++py)
                {
                    for (int px = 0; px < 2; ++px)
                    {
                        int conv_y = 2 * y + py;
                        int conv_x = 2 * x + px;
                        float sum = bias[n];

                        for (int c = 0; c < channels; ++c)
                        {
                            int input_off = c * height * width;
                            int kernel_off = n * channels * 9 + c * 9;

                            for (int u = 0; u < 3; ++u)
                            {
                                for (int v = 0; v < 3; ++v)
                                {
                                    float value = source[input_off + (conv_y + u) * width + conv_x + v];
                                    sum += value * kernel[kernel_off + u * 3 + v];
                                }
                            }
                        }

                        if (sum > maximum) maximum = sum;
                    }
                }

                target[n * out_height * out_width + y * out_width + x] = maximum;
            }
        }
    }
}

static void conv3_relu_pool2_quant(const float *source, const QuantLayer *layer,
                                   float *target, int channels, int height,
                                   int width, int filters)
{
    int out_height = (height - 2) / 2;
    int out_width = (width - 2) / 2;

    for (int n = 0; n < filters; ++n)
    {
        for (int y = 0; y < out_height; ++y)
        {
            for (int x = 0; x < out_width; ++x)
            {
                float maximum = 0.0f;

                for (int py = 0; py < 2; ++py)
                {
                    for (int px = 0; px < 2; ++px)
                    {
                        float value = quant_conv_at(source, layer, n,
                                                    2 * y + py, 2 * x + px,
                                                    channels, height, width);
                        if (value > maximum) maximum = value;
                    }
                }

                target[n * out_height * out_width + y * out_width + x] = maximum;
            }
        }
    }
}
#endif

static void relu(float *values, int count)
{
    for (int i = 0; i < count; ++i)
    {
        values[i] = values[i] > 0.0f ? values[i] : 0.0f;
    }
}

static void dense(const float *source, const float *matrix,
                  const float *bias, float *target, int rows, int columns)
{
    for (int j = 0; j < columns; ++j)
    {
        float sum = 0.0f;
        for (int i = 0; i < rows; ++i)
        {
            sum += source[i] * matrix[i * columns + j];
        }
        target[j] = sum + bias[j];
    }
}

static void dense_quant(const float *source, const QuantLayer *layer,
                        float *target, int rows, int columns)
{
    for (int j = 0; j < columns; ++j)
    {
        float sum = 0.0f;
        for (int i = 0; i < rows; ++i)
        {
            sum += source[i] * (float)layer->values[i * columns + j];
        }
        target[j] = sum * layer->scales[j] +
                    (layer->biases ? layer->biases[j] : 0.0f);
    }
}

static void dense_factorized(const float *source, const float *left,
                             const float *right, const float *bias,
                             float *target)
{
    for (unsigned k = 0; k < rank; ++k)
    {
        float sum = 0.0f;
        for (int i = 0; i < 288; ++i)
        {
            sum += source[i] * left[i * rank + k];
        }
        rank_output[k] = sum;
    }

    for (int j = 0; j < 64; ++j)
    {
        float sum = 0.0f;
        for (unsigned k = 0; k < rank; ++k)
        {
            sum += rank_output[k] * right[k * 64 + j];
        }
        target[j] = sum + bias[j];
    }
}

static float forward(void)
{
    float logit;
    const float *dense2_weights;
    const float *dense2_biases;

#if PLANES_FUSED
    if (quantized_weights)
    {
        conv3_relu_pool2_quant(input, &qconv1, pool1_output, 3, 20, 20, 64);
        conv3_relu_pool2_quant(pool1_output, &qconv2, pool2_output, 64, 9, 9, 32);
    }
    else
    {
        conv3_relu_pool2(input, weights + CONV1_WEIGHTS, weights + CONV1_BIASES,
                         pool1_output, 3, 20, 20, 64);
        conv3_relu_pool2(pool1_output, weights + CONV2_WEIGHTS, weights + CONV2_BIASES,
                         pool2_output, 64, 9, 9, 32);
    }
#else
    if (quantized_weights)
        conv3_valid_quant(input, &qconv1, conv1_output, 3, 20, 20, 64);
    else
        conv3_valid(input, weights + CONV1_WEIGHTS, weights + CONV1_BIASES,
                    conv1_output, 3, 20, 20, 64);
    relu(conv1_output, 64 * 18 * 18);
    pool2(conv1_output, pool1_output, 64, 18, 18);

    if (quantized_weights)
        conv3_valid_quant(pool1_output, &qconv2, conv2_output, 64, 9, 9, 32);
    else
        conv3_valid(pool1_output, weights + CONV2_WEIGHTS, weights + CONV2_BIASES,
                    conv2_output, 64, 9, 9, 32);
    relu(conv2_output, 32 * 7 * 7);
    pool2(conv2_output, pool2_output, 32, 7, 7);
#endif

    if (quantized_weights)
    {
        if (rank)
        {
            dense_quant(pool2_output, &qdense1, rank_output, 288, rank);
            dense_quant(rank_output, &qdense1_right, dense1_output, rank, 64);
        }
        else dense_quant(pool2_output, &qdense1, dense1_output, 288, 64);
        relu(dense1_output, 64);
        dense_quant(dense1_output, &qdense2, &logit, 64, 1);
    }
    else if (rank)
    {
        const float *left = weights + DENSE1_WEIGHTS;
        const float *right = left + 288 * rank;
        const float *biases = right + rank * 64;
        dense_factorized(pool2_output, left, right, biases, dense1_output);
        dense2_weights = biases + 64;
        dense2_biases = dense2_weights + 64;
        relu(dense1_output, 64);
        dense(dense1_output, dense2_weights, dense2_biases, &logit, 64, 1);
    }
    else
    {
        dense(pool2_output, weights + DENSE1_WEIGHTS, weights + DENSE1_BIASES,
              dense1_output, 288, 64);
        dense2_weights = weights + DENSE2_WEIGHTS;
        dense2_biases = weights + DENSE2_BIASES;
        relu(dense1_output, 64);
        dense(dense1_output, dense2_weights, dense2_biases, &logit, 64, 1);
    }
    return 1.0f / (1.0f + expf(-logit));
}

int main(int argc, char **argv)
{
    FILE *model_file, *dataset_file, *csv = NULL;
    unsigned count, confusion[2][2] = {{0, 0}, {0, 0}};
    double forward_seconds = 0.0;
    int result = 1;

    if (argc != 3 && argc != 4)
    {
        fprintf(stderr, "Usage: %s <converted_weights.bin> <images.bin> [results.csv]\n", argv[0]);
        return 1;
    }
    if (sizeof(float) != 4 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        FLT_MAX_EXP != 128 || ((const uint8_t*)&(const uint32_t){1})[0] != 1)
    {
        fprintf(stderr, "This program requires little-endian IEEE float32.\n");
        return 1;
    }

    model_file = fopen(argv[1], "rb");
    dataset_file = fopen(argv[2], "rb");
    if (argc == 4) csv = fopen(argv[3], "w");
    if (!model_file || !dataset_file || (argc == 4 && !csv))
    {
        fprintf(stderr, "Could not open model, dataset or output file.\n");
        goto cleanup;
    }
    if (load_weights(model_file) || read_dataset_header(dataset_file, &count) || !count)
    {
        fprintf(stderr, "Invalid model or dataset header.\n");
        goto cleanup;
    }
    if (csv) fprintf(csv, "index,label,probability,prediction\n");

    for (unsigned i = 0; i < count; ++i)
    {
        unsigned label;
        float probability;
        int prediction;

        if (read_u16(dataset_file, &label) || label > 1 ||
            fread(pixels, 1, INPUT_SIZE, dataset_file) != INPUT_SIZE)
        {
            fprintf(stderr, "Invalid image record %u.\n", i);
            goto cleanup;
        }
        for (int k = 0; k < INPUT_SIZE; ++k)
        {
            input[k] = pixels[k] * (1.0f / 255.0f);
        }

        clock_t started = clock();
        probability = forward();
        forward_seconds += (double)(clock() - started) / CLOCKS_PER_SEC;
        prediction = probability >= 0.5f ? 1 : 0;
        ++confusion[label][prediction];
        if (csv) fprintf(csv, "%u,%u,%.9g,%d\n", i, label, probability, prediction);
    }
    if (fgetc(dataset_file) != EOF)
    {
        fprintf(stderr, "Dataset contains trailing bytes.\n");
        goto cleanup;
    }

    printf("Images: %u\nAccuracy: %.8f\n", count,
           (double)(confusion[0][0] + confusion[1][1]) / count);
    printf("TN: %u  FP: %u  FN: %u  TP: %u\n",
           confusion[0][0], confusion[0][1], confusion[1][0], confusion[1][1]);
    printf("Mean forward clock time: %.3f ms\n", 1000.0 * forward_seconds / count);
    printf("Classifier: %s", rank ? "factorized" : "full");
    if (rank) printf(" (rank %u)", rank);
    printf("\nWeight format: %s\nWeight bytes: %zu\n",
           quantized_weights ? "int8 per output" : "float32",
           quantized_weights ? (size_t)quantized_bytes :
                               (size_t)weight_count * sizeof(float));
#if PLANES_FUSED
    printf("Activation buffers: %zu bytes (fused)\n",
           sizeof(pool1_output) + sizeof(pool2_output) + sizeof(dense1_output) +
           (size_t)rank * sizeof(float));
#else
    printf("Activation buffers: %zu bytes (baseline)\n",
           sizeof(conv1_output) + sizeof(pool1_output) + sizeof(conv2_output) +
           sizeof(pool2_output) + sizeof(dense1_output) + (size_t)rank * sizeof(float));
#endif
    result = 0;

cleanup:
    if (model_file) fclose(model_file);
    if (dataset_file) fclose(dataset_file);
    if (csv) fclose(csv);
    free(weights);
    free(quantized_weights);
    free(rank_output);
    return result;
}
