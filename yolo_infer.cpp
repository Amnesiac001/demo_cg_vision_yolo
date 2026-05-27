#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>

const std::string model_path = "best.onnx";
const int input_width = 640;
const int input_height = 640;
const float conf_threshold = 0.5;
const float nms_threshold = 0.45;

int main() {
    cv::dnn::Net net = cv::dnn::readNetFromONNX(model_path);
    if (net.empty()) {
        std::cerr << "Failed to load model" << std::endl;
        return -1;
    }
    std::cout << "Model loaded successfully!" << std::endl;

    cv::Mat img = cv::imread("test.jpg");
    if (img.empty()) {
        std::cerr << "Failed to read image" << std::endl;
        return -1;
    }

    cv::Mat blob;
    cv::dnn::blobFromImage(img, blob, 1/255.0, cv::Size(input_width, input_height), cv::Scalar(), true, false);
    net.setInput(blob);

    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());

    // YOLO11输出维度是 [1, 84, 8400]，需要转置为 [8400, 84]
    cv::Mat output = outputs[0].reshape(1, outputs[0].size[1]);
    cv::transpose(output, output);

    float x_factor = img.cols / (float)input_width;
    float y_factor = img.rows / (float)input_height;

    std::vector<int> class_ids;
    std::vector<float> confs;
    std::vector<cv::Rect> boxes;

    const int rows = output.rows;
    const int num_classes = 6;

    for (int i = 0; i < rows; ++i) {
        float cx = output.at<float>(i, 0);
        float cy = output.at<float>(i, 1);
        float w = output.at<float>(i, 2);
        float h = output.at<float>(i, 3);

        float confidence = 0;
        int class_id = -1;
        for (int j = 0; j < num_classes; ++j) {
            float score = output.at<float>(i, 4 + j);
            if (score > confidence) {
                confidence = score;
                class_id = j;
            }
        }

        if (confidence >= conf_threshold) {
            int left = int((cx - 0.5 * w) * x_factor);
            int top = int((cy - 0.5 * h) * y_factor);
            int width = int(w * x_factor);
            int height = int(h * y_factor);

            boxes.emplace_back(left, top, width, height);
            confs.push_back(confidence);
            class_ids.push_back(class_id);
        }
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confs, conf_threshold, nms_threshold, indices);

    for (int idx : indices) {
        cv::Rect box = boxes[idx];
        cv::rectangle(img, box, cv::Scalar(0, 255, 0), 2);

        int center_x = box.x + box.width / 2;
        int center_y = box.y + box.height / 2;
        cv::circle(img, cv::Point(center_x, center_y), 5, cv::Scalar(0, 0, 255), -1);

        std::cout << "Center: (" << center_x << ", " << center_y << ")" << std::endl;
    }

    cv::imwrite("result.jpg", img);
    std::cout << "Result saved as result.jpg" << std::endl;

    return 0;
}
