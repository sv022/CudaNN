#pragma once
#include<iostream>
#include<string>
#include<sstream>
#include<fstream>
#include<vector>
#include <cassert>

#include"matrix/matrix.cuh"
#include"utils/progressbar.h"
#include"utils/utils.h"
#include"utils/structure.h"
#include"utils/logging.h"

#include"file/file.cuh"

#include"optimizer/optimizer.cuh"
#include"loss/loss.cuh"
#include"dense.cu"
#include"conv.cu"
#include"maxpooling.cu"
#include"activation.cu"
#include"dropout.cu"
#include"batchnorm.cu"


class NeuralNetwork 
{
private:
    std::vector<Layer*> layers;
    std::shared_ptr<Optimizer> optimizer;
    LossType loss_function;

    ImageShape input_shape = ImageShape(0);
    int input_nodes;
    int output_nodes;

    float *d_input = nullptr;
    float *d_output_errors  = nullptr;
    float *h_output_errors  = nullptr;

    size_t d_input_cap = 0, d_err_cap = 0;


    float calculateLoss(const float* target_batch, int current_batch_size);
    int calculateAccuracy(float* target_batch, int current_batch_size);
    int getMaxActivationIndex(float *target);

    public:
    NeuralNetwork(float lr, LossType loss = LossType::MSE, OptimizerType opt = OptimizerType::SGD);
    NeuralNetwork(const NetworkStructure* structure);
    ~NeuralNetwork() { cudaFree(d_input); cudaFree(d_output_errors); free(h_output_errors); }
    void add_layer(Layer* Layer);
    void set_learning_rate(float lr);
    void set_batch_size(int bs);
    void set_is_training(bool training);

    void forward(float *inputs, int current_batch_size);
    void backward(float *inputs, float *targets, int current_batch_size);
    int predict(float *input);
    void train(std::string data, int data_size, int epochs, int batch_size, float* train_loss_by_epoch, float* val_loss_by_epoch, float val_fraction = 0.0f, std::string checkpoint_path = "", float* val_accuracy = nullptr, float* train_accuracy_history = nullptr, float* val_accuracy_history = nullptr);
    float test(std::string filePath, int data_size, int* test_targets, int* test_guesses);

    void get_outputs(float* dst) const { std::memcpy(dst, layers.back()->outputs, (size_t)output_nodes * sizeof(float)); };
    int get_output_nodes() const { return output_nodes; };
    ImageShape get_input_shape() const { return input_shape; };
    ActivationType get_output_activation() const  { return layers.back()->activation_type; }

    void log_structure();

    void save_weights(std::string path);
    void load_weights(std::string path);

    friend void synth_reference_forward(NeuralNetwork*, float*);
    friend void synth_reference_backward(NeuralNetwork*, float*, float*, int);
    friend void test_synth_forward_chain_equivalence();
    friend void synth_one_step_equivalence(OptimizerType, float);
    friend void test_synth_batch_independence();
    friend void test_synth_dropout_modes();
    friend void test_synth_transitions();
};

NeuralNetwork::NeuralNetwork(float lr, LossType loss, OptimizerType opt) {
    switch (opt) {
        case OptimizerType::Momentum:
            optimizer = std::make_shared<Momentum>(lr, 0.9f);
            break;
        case OptimizerType::Adam:
            optimizer = std::make_shared<Adam>(lr, 0.9f, 0.999f, 1e-8f);
            break;
        default:
            optimizer = std::make_shared<SGD>(lr);
    }
    loss_function = loss;
    input_nodes = 0;
    output_nodes = 0;
}

NeuralNetwork::NeuralNetwork(const NetworkStructure* structure) {

    switch (structure->opt_type) {
        case OptimizerType::Momentum:
            optimizer = std::make_shared<Momentum>(structure->learning_rate, 0.9f);
            break;
        case OptimizerType::Adam:
            optimizer = std::make_shared<Adam>(structure->learning_rate, 0.9f, 0.999f, 1e-8f);
            break;
        default:
            optimizer = std::make_shared<SGD>(structure->learning_rate);
    }
    loss_function = structure->loss_type;

    int cur_channels = 0;

    for (LayerStructure* layer : structure->layers) {
        if (layer->layer_type == LayerType::Conv) {
            auto* c = static_cast<ConvStructure*>(layer);
            Conv* conv = new Conv(c->input_height, c->input_width, c->channels, c->kernel_size, c->num_kernels, c->stride, c->padding);
            if (layers.size() == 0) input_shape = ImageShape(c->channels, c->input_height, c->input_width);
            cur_channels = c->num_kernels; 
            add_layer(conv);

        } else if (layer->layer_type == LayerType::Pool) {
            auto* p = static_cast<PoolStructure*>(layer);
            MaxPooling* pool = new MaxPooling(p->input_width, p->input_height, p->channels, p->pool, p->stride);
            if (layers.size() == 0) input_shape = ImageShape(p->channels, p->input_height, p->input_width);
            cur_channels = p->channels; 
            add_layer(pool);

        } else if (layer->layer_type == LayerType::Dense) {
            auto* d = static_cast<DenseStructure*>(layer);
            Dense* dense = new Dense(d->input_nodes, d->output_nodes);
            if (layers.size() == 0) input_shape = ImageShape(d->input_nodes);
            cur_channels = d->output_nodes;
            add_layer(dense);

        } else if (layer->layer_type == LayerType::Activation) {
            auto* a = static_cast<ActivationStructure*>(layer);
            int inferred_size = a->size;
            if (inferred_size == 0) {
                if (layers.empty()) {
                    std::cerr << "Activation layer cannot be the first layer in the network." << std::endl;
                    std::exit(1);
                }
                inferred_size = layers.back()->output_size;
            }
            Activation* activation = new Activation(inferred_size, a->activation_type);
            add_layer(activation);

        } else if (layer->layer_type == LayerType::Dropout) {
            auto* dr = static_cast<DropoutStructure*>(layer);
            int inferred_size = dr->size;
            if (inferred_size == 0) {
                if (layers.empty()) {
                    std::cerr << "Dropout layer cannot be the first layer in the network." << std::endl;
                    std::exit(1);
                }
                inferred_size = layers.back()->output_size;
            }
            Dropout* dropout = new Dropout(inferred_size, dr->drop_prob);
            add_layer(dropout);

        } else if (layer->layer_type == LayerType::BatchNorm) {
            if (layers.empty()) {
                std::cerr << "BatchNorm layer cannot be the first layer in the network." << std::endl;
                std::exit(1);
            }
            BatchNorm* bn = new BatchNorm(layers.back()->output_size, cur_channels);
            add_layer(bn);

        } else {
            std::cerr << "Unknown layer type in NetworkStructure" << std::endl;
            std::exit(1);
        }
    }
}


void NeuralNetwork::log_structure() {
    std::cout << "Layer count: " << layers.size() << std::endl;
    for (size_t i = 0; i < layers.size(); ++i) {
        std::cout << "Layer " << i + 1 << ": Size = " << layers[i]->size << ", Output Size = " << layers[i]->output_size << std::endl;
    }
    std::cout << "Learning Rate: " << optimizer->get_lr() << std::endl;
}

void NeuralNetwork::add_layer(Layer* layer){
    layer->optimizer = optimizer;
    if (layers.size() == 0) {
        layers.push_back(layer);
        input_nodes = layer->size;
        output_nodes = layer->output_size;
        layer->compute_input_grad = false;
        return;
    }
    if (layer->size != layers.back()->output_size) {
        std::cerr << "Unmatched layer " << layers.size() + 1 << " dim: " << layer->size << ' ' << "(expected " << layers.back()->output_size << ")" << '\n';
        exit(1);
    }

    layers.push_back(layer);
    output_nodes = layer->output_size;
}

void NeuralNetwork::set_learning_rate(float lr){
    optimizer->set_lr(lr);
}

void NeuralNetwork::set_is_training(bool training) {
    for (auto* layer : layers) layer->set_is_training(training);
}

void NeuralNetwork::set_batch_size(int bs) {
    for (auto* layer : layers) layer->set_batch_size(bs);
}

float NeuralNetwork::calculateLoss(const float* target_batch, int current_batch_size) {
    const float* output_batch = layers.back()->outputs;
    float loss = 0.0f;

    for (int b = 0; b < current_batch_size; ++b) {
        const float* output = output_batch + (size_t)b * output_nodes;
        const float* target = target_batch + (size_t)b * output_nodes;

        for (int i = 0; i < output_nodes; ++i) {
            loss += loss_value(output[i], target[i], loss_function);
        }
    }

    return loss;
}

int NeuralNetwork::calculateAccuracy(float* target_batch, int current_batch_size) {
    float* output_batch = layers.back()->outputs;
    int correct = 0;

    for (int b = 0; b < current_batch_size; ++b) {
        float* output = output_batch + (size_t)b * output_nodes;
        float* target = target_batch + (size_t)b * output_nodes;

        if (getMaxActivationIndex(output) == getMaxActivationIndex(target)) {
            ++correct;
        }
    }

    return correct;
}

void NeuralNetwork::forward(float *inputs, int current_batch_size) {
    size_t n = (size_t)current_batch_size * input_nodes;
    ensure_device(&d_input, &d_input_cap, n);
    cudaMemcpy(d_input, inputs, n * sizeof(float), cudaMemcpyHostToDevice);
    float *d_in = d_input;
    for (auto &layer : layers) {
        layer->forward(d_in);
        d_in = layer->d_outputs;
    }
    Layer *last = layers.back();
    cudaMemcpy(last->outputs, last->d_outputs, (size_t)current_batch_size * output_nodes * sizeof(float), cudaMemcpyDeviceToHost);
}

void NeuralNetwork::backward(float * /*inputs*/, float *targets, int current_batch_size) {
    int num_layers = layers.size();
    size_t n_err = (size_t)current_batch_size * output_nodes;

    h_output_errors = (float*)realloc(h_output_errors, n_err * sizeof(float));
    const float *output = layers.back()->outputs;
    for (size_t i = 0; i < n_err; ++i) h_output_errors[i] = targets[i] - output[i];
    ensure_device(&d_output_errors, &d_err_cap, n_err);
    cudaMemcpy(d_output_errors, h_output_errors, n_err * sizeof(float), cudaMemcpyHostToDevice);

    bool raw_gradient_for_last_layer =
        (layers.back()->activation_type == ActivationType::Sigmoid && loss_function == LossType::BinaryCrossEntropy) ||
        (layers.back()->activation_type == ActivationType::Softmax && loss_function == LossType::CategoricalCrossEntropy);

    float *d_err = d_output_errors;
    for (int i = num_layers - 1; i >= 0; --i) {
        float *d_layer_in = (i == 0) ? d_input : layers[i - 1]->d_outputs;
        d_err = (i == num_layers - 1)
              ? layers[i]->backward(d_layer_in, d_err, raw_gradient_for_last_layer)
              : layers[i]->backward(d_layer_in, d_err);
    }
    optimizer->step();
}


void NeuralNetwork::train(std::string data, int data_size, int epochs, int batch_size, float* train_loss_by_epoch, float* val_loss_by_epoch, float val_fraction, std::string checkpoint_path, float* val_accuracy, float* train_accuracy_history, float* val_accuracy_history) {
    DatasetFile train_file(data, data_size, input_shape, output_nodes, batch_size, val_fraction);
    if (val_accuracy) *val_accuracy = -1.0f;

    int num_batches = train_file.get_train_num_batches();
    int progress_tick = num_batches / 100;
    if (num_batches < 100) progress_tick = 1;

    int val_num_batches = train_file.get_val_num_batches();

    float train_epoch_loss = 0.0f;
    float val_epoch_loss = 0.0f;

    int last_batch_size_set = -1;

    bool do_validation = (val_fraction > 0.0f) && train_file.has_val();
    bool save_best = (checkpoint_path != "");
    
    int best_correct = -1;
    float best_loss = 1e10;

    for (int epoch = 1; epoch <= epochs; epoch++) {

        set_is_training(true);
        train_file.use_train();
        train_file.shuffle();

        float total_loss = 0.0f;
        int correct = 0;

        for (int b = 0; b < num_batches; b++) {
            if (b > 0) train_file.next_batch();

            int current_batch_size = train_file.current_batch_size;

            if (current_batch_size != last_batch_size_set) {
                for (auto &layer : layers) layer->set_batch_size(current_batch_size);
                last_batch_size_set = current_batch_size;
            }

            forward(train_file.image_batch, current_batch_size);

            total_loss += calculateLoss(train_file.target_batch, current_batch_size);
            correct += calculateAccuracy(train_file.target_batch, current_batch_size);

            backward(train_file.image_batch, train_file.target_batch, current_batch_size);

            if (b % progress_tick == 0 && b != 0) {
                log_train_process(epochs, epoch, num_batches, b, train_epoch_loss, val_epoch_loss);
            }
        }

        float train_loss = total_loss / (float)(train_file.get_train_size());
        train_loss_by_epoch[epoch - 1] = train_loss;
        if (train_accuracy_history)
            train_accuracy_history[epoch - 1] = (float)correct / (float)train_file.get_train_size();
        train_epoch_loss = train_loss;

        if (!do_validation) {
            const bool improved = correct > best_correct || (correct == best_correct && train_loss < best_loss);
            if (improved && save_best) {
                save_weights(checkpoint_path);
                best_correct = correct;
                best_loss = train_loss;
                log_save_best_weights(epoch, best_correct, best_loss);
            }
            continue;
        }

        set_is_training(false);
        train_file.use_val();

        float val_total_loss = 0.0f;
        int val_correct = 0;

        for (int b = 0; b < val_num_batches; b++) {
            if (b > 0) train_file.next_batch();

            int current_batch_size = train_file.current_batch_size;

            if (current_batch_size != last_batch_size_set) {
                for (auto &layer : layers) layer->set_batch_size(current_batch_size);
                last_batch_size_set = current_batch_size;
            }

            forward(train_file.image_batch, current_batch_size);

            val_total_loss += calculateLoss(train_file.target_batch, current_batch_size);
            val_correct += calculateAccuracy(train_file.target_batch, current_batch_size);
        }

        float val_loss = val_total_loss / (float)(train_file.get_val_size());

        val_loss_by_epoch[epoch - 1] = val_loss;
        const float epoch_val_accuracy = (float)val_correct / (float)train_file.get_val_size();
        if (val_accuracy_history) val_accuracy_history[epoch - 1] = epoch_val_accuracy;
        val_epoch_loss = val_loss;

        const bool improved = val_correct > best_correct || (val_correct == best_correct && val_loss < best_loss);
        if (val_accuracy && (!save_best || improved))
            *val_accuracy = epoch_val_accuracy;
        if (improved && save_best) {
            save_weights(checkpoint_path);
            best_correct = val_correct;
            best_loss = val_loss;
            log_save_best_weights(epoch, best_correct, best_loss);
        }

        set_is_training(true);
    }
}

float NeuralNetwork::test(std::string filePath, int data_size, int* test_targets, int* test_guesses) {
    DatasetFile test_file(filePath, data_size, input_shape, output_nodes, 1);

    for (auto &layer : layers) layer->set_batch_size(1);
    set_is_training(false);

    int correctGuesses = 0;
    int progress_tick = data_size / 100;
    if (data_size < 100) progress_tick = 1;

    for (int i = 0; i < data_size; i++) {
        int result = predict(test_file.image_batch);
        int test_target = getMaxActivationIndex(test_file.target_batch);

        if (result == test_target) correctGuesses++;

        if (i % progress_tick == 0 && i != 0){
            log_test_process(data_size, i);
        }

        test_targets[i] = test_target;
        test_guesses[i] = result;

        if (i != data_size - 1) test_file.next_batch();
    }

    return (float)correctGuesses / data_size;
}


int NeuralNetwork::getMaxActivationIndex(float *target){
	if (output_nodes == 1) {
		if (target[0] < 0.5f) return 0;
		if (target[0] >= 0.5f) return 1;
		throw std::runtime_error("Incorrent output values.");
	}
	int maxIndex = -1;
	float maxVal = -1000000;
	for (unsigned i = 0; i < output_nodes; i++){
		if (target[i] > maxVal) {
			maxVal = target[i];
			maxIndex = i;
		}
	}
	if (maxIndex == -1) throw std::runtime_error("Incorrent output values.");
	return maxIndex;
}

int NeuralNetwork::predict(float *input){
    forward(input, 1);
    int prediction = getMaxActivationIndex(layers.back()->outputs);
    return prediction;
}


void NeuralNetwork::save_weights(std::string path) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("Failed to create or truncate weights file: " + path);
    file.close();

    if (!file) throw std::runtime_error("Failed to close weights: " + path);
    
    for (auto &layer : layers) {
        layer->save_weights(path);
    }
}

void NeuralNetwork::load_weights(std::string path) {
    if (!check_file_exists(path)) {
        std::cerr << "Failed to load weights " << path << ". File does not exist." << '\n';
        exit(1);
    }

    int bytes_to_skip = 0;

    for (auto &layer : layers) {
        bytes_to_skip += sizeof(float) * layer->load_weights(path, bytes_to_skip);
    }
}
