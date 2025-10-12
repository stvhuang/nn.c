#ifndef NN_H
#define NN_H

#include <stdbool.h>
#include <stdint.h>

/*
 * Layers
 */
typedef enum {
    LAYER_LINEAR,
    LAYER_RELU,
    LAYER_SIGMOID,
    LAYER_SOFTMAX,
} LayerType;

// A single struct represents every layer.
// Linear layers own weights, bias and gradient accumulators.
// Activation layers (e.g., ReLU, Sigmoid and Softmax) only use the input/output caches.
typedef struct {
    LayerType type;
    uint32_t in_features;
    uint32_t out_features;
    bool bias;  // Linear only; if false, B and dB are NULL.

    // Weights and biases for Linear layers; NULL for activation layers.
    double* W;  // shape: [out_features * in_features]
    double* B;  // shape: [out_features]; NULL when bias is false
    double* dW;  // gradient accumulator, shape: same as W
    double* dB;  // gradient accumulator, shape: same as B; NULL when bias is false

    // Caches for input and output for backward pass.
    double* inp;  // input, shape: [in_features]
    double* out;  // output, shape: [out_features]
} Layer_t;

Layer_t* Linear_new(uint32_t in_features, uint32_t out_features, bool bias);
Layer_t* Sigmoid_new(uint32_t features);
Layer_t* Softmax_new(uint32_t features);
Layer_t* ReLU_new(uint32_t features);
void Layer_free(Layer_t* l);

// Layer_forward returns a pointer to the layer's output buffer (valid until the next forward call on the same layer).
const double* Layer_forward(Layer_t* l, const double* x);

void Layer_backward(Layer_t* l, const double* grad_out, double* grad_in);

void Layer_zero_grad(Layer_t* l);
void Layer_step(Layer_t* l, double lr);

/*
 * Network
 */
typedef struct {
    uint32_t num_layers;
    Layer_t** layers;

    // Two buffers to ping-pong gradients during backprop.
    double* buf_a;
    double* buf_b;
} Network_t;

// Network_new copies the layers array (but takes ownership of the layers
// themselves, freeing them in Network_free).
Network_t* Network_new(Layer_t** layers, uint32_t num_layers);
void Network_free(Network_t* net);

const double* Network_forward(Network_t* net, const double* x);
void Network_backward(Network_t* net, const double* grad_out);
void Network_zero_grad(Network_t* net);
void Network_step(Network_t* net, double lr);

/*
 * Losses
 */
double mse_loss(const double* pred, const double* target, uint32_t n, double* grad);

// Expects y_pred to be a probability distribution (e.g. after Softmax) and y_true to be one-hot (or any distribution).
double cross_entropy_loss(const double* y_pred, const double* y_true, uint32_t n, double* grad);

#endif  // NN_H
