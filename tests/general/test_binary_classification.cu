#include "../../network/train.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

static int failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { std::cerr << "[FAIL] " << msg << "\n"; ++failed; } \
    else std::cout << "[ OK ] " << msg << "\n"; \
} while (0)

static void write_weights(const char* path, float weight, float bias) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write((const char*)&weight, sizeof(float));
    file.write((const char*)&bias, sizeof(float));
}

static void write_multiclass_weights(const char* path) {
    const float weights[4] = {-10.f, 10.f, 5.f, -5.f};
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write((const char*)weights, sizeof(weights));
}

static void write_bin(const char* path) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    const uint8_t version = 2, channels = 1;
    const uint16_t width = 1, height = 1, classes = 2;
    const uint32_t count = 2;
    file.write("IMGS", 4);
    file.write((const char*)&version, 1);
    file.write((const char*)&width, 2);
    file.write((const char*)&height, 2);
    file.write((const char*)&channels, 1);
    file.write((const char*)&classes, 2);
    for (const char* name : {"negative", "positive"}) {
        const uint16_t length = (uint16_t)std::strlen(name);
        file.write((const char*)&length, 2);
        file.write(name, length);
    }
    file.write((const char*)&count, 4);
    const uint16_t labels[2] = {0, 1};
    const uint8_t pixels[2] = {0, 255};
    for (int i = 0; i < 2; ++i) {
        file.write((const char*)&labels[i], 2);
        file.write((const char*)&pixels[i], 1);
    }
}

static void write_ppm(const std::string& path, uint8_t value) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << "P6\n1 1\n255\n";
    const char pixels[3] = {(char)value, (char)value, (char)value};
    file.write(pixels, 3);
}

static std::vector<float> read_history(const std::string& json, const std::string& name) {
    const size_t key = json.find("\"" + name + "\": [");
    if (key == std::string::npos) return {};
    const size_t begin = json.find('[', key);
    const size_t end = json.find(']', begin);
    std::istringstream values(json.substr(begin + 1, end - begin - 1));
    std::vector<float> history;
    float value;
    char comma;
    while (values >> value) {
        history.push_back(value);
        values >> comma;
    }
    return history;
}

int main() {
    const char* csv_path = "_tmp_binary.csv";
    const char* bin_path = "_tmp_binary.bin";
    const char* weights_path = "_tmp_binary_weights.bin";
    const std::string image_dir = "_tmp_binary_images";

    {
        std::ofstream file(csv_path);
        file << "label,pixel\n0,0\n1,1\n0,0\n1,1\n";
    }
    write_bin(bin_path);

#ifdef _WIN32
    _mkdir(image_dir.c_str());
#else
    mkdir(image_dir.c_str(), 0755);
#endif
    write_ppm(image_dir + "/negative.ppm", 0);
    write_ppm(image_dir + "/positive.ppm", 255);
    {
        std::ofstream file(image_dir + "/labels.txt");
        file << "negative.ppm 0\npositive.ppm 1\n";
    }

    try {
        DatasetFile csv(csv_path, 2, 1, 1, 2);
        CHECK(csv.target_batch[0] == 0.f && csv.target_batch[1] == 1.f,
              "CSV labels are scalar 0 and 1");

        DatasetFile bin(bin_path, 2, ImageShape(1, 1, 1), 1, 2);
        CHECK(bin.target_batch[0] == 0.f && bin.target_batch[1] == 1.f &&
              bin.image_batch[0] == 0.f && bin.image_batch[1] == 1.f,
              "IMGS v2 keeps two class names and scalar binary targets");

#if NN_HAS_IMAGES
        DatasetFile images(image_dir, 2, ImageShape(3, 1, 1), 1, 2);
        CHECK(images.target_batch[0] == 0.f && images.target_batch[1] == 1.f,
              "image directory labels are scalar 0 and 1");
#endif

        NetworkStructure structure(0.5f, OptimizerType::SGD, LossType::BinaryCrossEntropy);
        structure.add_dense(1, 1);
        structure.add_activation(1, ActivationType::Sigmoid);
        NeuralNetwork net(&structure);

        write_weights(weights_path, 10.f, -5.f);
        net.load_weights(weights_path);
        float negative[1] = {0.f}, positive[1] = {1.f};
        CHECK(net.predict(negative) == 0 && net.predict(positive) == 1,
              "predict uses the 0.5 threshold for one sigmoid output");

        int targets[2], guesses[2];
        const float accuracy = net.test(csv_path, 2, targets, guesses);
        CHECK(accuracy == 1.f && targets[0] == 0 && targets[1] == 1 &&
              guesses[0] == 0 && guesses[1] == 1,
              "test reports both binary classes correctly");

        write_weights(weights_path, 0.f, 0.f);
        net.load_weights(weights_path);
        CHECK(net.predict(negative) == 1, "probability 0.5 selects the positive class");
        std::vector<float> loss(20), val_loss(20);
        net.train(csv_path, 2, 20, 2, loss.data(), val_loss.data());
        CHECK(std::isfinite(loss.front()) && std::isfinite(loss.back()) &&
              loss.back() < loss.front(), "sigmoid and BCE training reduces loss");

        NetworkStructure multiclass(0.5f, OptimizerType::SGD, LossType::CategoricalCrossEntropy);
        multiclass.add_dense(1, 2);
        multiclass.add_activation(2, ActivationType::Softmax);
        NeuralNetwork multi(&multiclass);
        write_multiclass_weights(weights_path);
        multi.load_weights(weights_path);
        CHECK(multi.predict(negative) == 0 && multi.predict(positive) == 1,
              "multiclass prediction still uses argmax");
        const float multi_accuracy = multi.test(csv_path, 2, targets, guesses);
        CHECK(multi_accuracy == 1.f && targets[0] == 0 && targets[1] == 1,
              "multiclass test still reads one-hot labels");

        const std::string run_dir = "_tmp_binary_run";
#ifdef _WIN32
        _mkdir(run_dir.c_str());
        _mkdir((run_dir + "/runs").c_str());
#else
        mkdir(run_dir.c_str(), 0755);
        mkdir((run_dir + "/runs").c_str(), 0755);
#endif
        train(&structure, 3, 2, 4, 0.5f, csv_path, WeightsMode::Best,
              "-", run_dir, "binary_validation");

        const std::string report_path = run_dir + "/runs/binary_validation.run.json";
        const std::string checkpoint_path = run_dir + "/runs/binary_validation.bin";
        std::ifstream report(report_path);
        const std::string json((std::istreambuf_iterator<char>(report)), std::istreambuf_iterator<char>());
        const std::string key = "\"valAccuracy\": ";
        const size_t pos = json.find(key);
        const bool saved = pos != std::string::npos && json.substr(pos + key.size(), 4) != "null";
        CHECK(saved && json.find("\"testAccuracy\"") == std::string::npos &&
              json.find("\"testDataSize\"") == std::string::npos &&
              json.find("\"testTargets\"") == std::string::npos &&
              json.find("\"testGuesses\"") == std::string::npos,
              "training report saves validation accuracy without test data");
        const auto train_history = read_history(json, "trainAccuracyHistory");
        const auto val_history = read_history(json, "valAccuracyHistory");
        CHECK(train_history.size() == 3 && val_history.size() == 3 &&
              std::all_of(train_history.begin(), train_history.end(), [](float v) { return v >= 0.f && v <= 1.f; }) &&
              std::all_of(val_history.begin(), val_history.end(), [](float v) { return v >= 0.f && v <= 1.f; }),
              "report contains train and validation accuracy for every epoch");
        if (saved) {
            const float recorded_accuracy = std::stof(json.substr(pos + key.size()));
            CHECK(val_history.size() == 3 &&
                  std::fabs(recorded_accuracy - *std::max_element(val_history.begin(), val_history.end())) < 1e-6f,
                  "best validation accuracy matches the epoch history");
            NeuralNetwork best(&structure);
            best.load_weights(checkpoint_path);
            DatasetFile split(csv_path, 4, 1, 1, 1, 0.5f);
            split.use_val();
            int correct = 0;
            for (int i = 0; i < split.get_val_size(); ++i) {
                if (best.predict(split.image_batch) == (int)split.target_batch[0]) ++correct;
                if (i + 1 < split.get_val_size()) split.next_batch();
            }
            CHECK(std::fabs(recorded_accuracy - (float)correct / split.get_val_size()) < 1e-6f,
                  "reported validation accuracy belongs to the saved best checkpoint");
        }

        train(&structure, 1, 2, 4, 0.0f, csv_path, WeightsMode::Best,
              "-", run_dir, "binary_no_validation");
        const std::string no_val_report = run_dir + "/runs/binary_no_validation.run.json";
        const std::string no_val_checkpoint = run_dir + "/runs/binary_no_validation.bin";
        std::ifstream no_val_file(no_val_report);
        const std::string no_val_json((std::istreambuf_iterator<char>(no_val_file)), std::istreambuf_iterator<char>());
        CHECK(no_val_json.find("\"valAccuracy\": null") != std::string::npos &&
              no_val_json.find("\"valLossHistory\": []") != std::string::npos &&
              read_history(no_val_json, "valAccuracyHistory").empty() &&
              read_history(no_val_json, "trainAccuracyHistory").size() == 1,
              "no validation leaves an empty validation accuracy history");

        train(&structure, 2, 2, 4, 0.5f, csv_path, WeightsMode::Final,
              "-", run_dir, "binary_final_validation");
        const std::string final_report = run_dir + "/runs/binary_final_validation.run.json";
        const std::string final_weights = run_dir + "/runs/binary_final_validation.bin";
        std::ifstream final_file(final_report);
        const std::string final_json((std::istreambuf_iterator<char>(final_file)), std::istreambuf_iterator<char>());
        const auto final_history = read_history(final_json, "valAccuracyHistory");
        const size_t final_pos = final_json.find(key);
        CHECK(final_pos != std::string::npos && final_history.size() == 2 &&
              std::fabs(std::stof(final_json.substr(final_pos + key.size())) - final_history.back()) < 1e-6f,
              "final validation accuracy matches the last epoch");
        report.close();
        no_val_file.close();
        final_file.close();
        std::remove(report_path.c_str());
        std::remove(checkpoint_path.c_str());
        std::remove(no_val_report.c_str());
        std::remove(no_val_checkpoint.c_str());
        std::remove(final_report.c_str());
        std::remove(final_weights.c_str());
#ifdef _WIN32
        _rmdir((run_dir + "/runs").c_str());
        _rmdir(run_dir.c_str());
#else
        rmdir((run_dir + "/runs").c_str());
        rmdir(run_dir.c_str());
#endif
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] unexpected exception: " << e.what() << "\n";
        ++failed;
    }

    std::remove(csv_path);
    std::remove(bin_path);
    std::remove(weights_path);
    std::remove((image_dir + "/negative.ppm").c_str());
    std::remove((image_dir + "/positive.ppm").c_str());
    std::remove((image_dir + "/labels.txt").c_str());
#ifdef _WIN32
    _rmdir(image_dir.c_str());
#else
    rmdir(image_dir.c_str());
#endif

    return failed == 0 ? 0 : 1;
}
