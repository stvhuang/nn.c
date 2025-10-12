// nn: implementation. See nn.h for the public API.

#include "nn.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Standard normal sample N(0, 1) via the Box-Muller transform.
static double randn(void)
{
    double u1 = ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
    double u2 = ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

// Kaiming initialization for weights of a linear layer.
static void kaiming_init(double* W, uint32_t out_features, uint32_t in_features)
{
    for (uint32_t i = 0; i < out_features * in_features; ++i) {
        W[i] = randn() * sqrt(2.0 / (double)in_features);
    }
}

/*
 * Layers
 */
Layer_t* Linear_new(uint32_t in_features, uint32_t out_features, bool bias)
{
    Layer_t* l = (Layer_t*)calloc(1, sizeof(Layer_t));
    l->type = LAYER_LINEAR;
    l->in_features = in_features;
    l->out_features = out_features;
    l->bias = bias;

    // W
    l->W = (double*)malloc(sizeof(double) * out_features * in_features);
    kaiming_init(l->W, out_features, in_features);
    l->dW = (double*)calloc(out_features * in_features, sizeof(double));

    // B
    if (bias) {
        l->B = (double*)calloc(out_features, sizeof(double));
        l->dB = (double*)calloc(out_features, sizeof(double));
    } else {
        l->B = NULL;
        l->dB = NULL;
    }

    l->inp = (double*)calloc(in_features, sizeof(double));
    l->out = (double*)calloc(out_features, sizeof(double));

    return l;
}

static Layer_t* Activation_new(LayerType type, uint32_t in_features)
{
    Layer_t* l = (Layer_t*)calloc(1, sizeof(Layer_t));
    l->type = type;
    l->in_features = in_features;
    l->out_features = in_features;

    l->inp = (double*)calloc(in_features, sizeof(double));
    l->out = (double*)calloc(in_features, sizeof(double));

    return l;
}
Layer_t* Sigmoid_new(uint32_t in_features) { return Activation_new(LAYER_SIGMOID, in_features); }
Layer_t* Softmax_new(uint32_t in_features) { return Activation_new(LAYER_SOFTMAX, in_features); }
Layer_t* ReLU_new(uint32_t in_features) { return Activation_new(LAYER_RELU, in_features); }
void Layer_free(Layer_t* l)
{
    // W
    free(l->W);
    free(l->dW);

    // B
    free(l->B);
    free(l->dB);

    // I/O
    free(l->inp);
    free(l->out);

    free(l);
}

const double* Layer_forward(Layer_t* l, const double* x)
{
    // Copy input to layer's input buffer for backward pass
    memcpy(l->inp, x, sizeof(double) * l->in_features);

    switch (l->type) {
    case LAYER_LINEAR:
        for (uint32_t i = 0; i < l->out_features; ++i) {
            double acc = l->bias ? l->B[i] : 0.0;
            for (uint32_t j = 0; j < l->in_features; ++j) {
                acc += l->W[i * l->in_features + j] * x[j];
            }
            l->out[i] = acc;
        }
        break;

    case LAYER_SIGMOID:
        for (uint32_t i = 0; i < l->in_features; ++i) {
            l->out[i] = 1.0 / (1.0 + exp(-x[i]));
        }
        break;

    case LAYER_RELU:
        for (uint32_t i = 0; i < l->in_features; ++i) {
            l->out[i] = x[i] > 0.0 ? x[i] : 0.0;
        }
        break;

    case LAYER_SOFTMAX: {
        // Subtract max for numerical stability
        double max = x[0];
        for (uint32_t i = 1; i < l->in_features; ++i) {
            if (x[i] > max) {
                max = x[i];
            }
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < l->in_features; ++i) {
            l->out[i] = exp(x[i] - max);
            sum += l->out[i];
        }
        for (uint32_t i = 0; i < l->in_features; ++i) {
            l->out[i] /= sum;
        }
        break;
    }
    }

    return l->out;
}

void Layer_backward(Layer_t* l, const double* grad_out, double* grad_inp)
{
    switch (l->type) {
    case LAYER_LINEAR:
        for (uint32_t i = 0; i < l->out_features; ++i) {
            // dW += grad_out * inp
            for (uint32_t j = 0; j < l->in_features; ++j) {
                l->dW[i * l->in_features + j] += grad_out[i] * l->inp[j];
            }

            // dB += grad_out
            if (l->bias) {
                l->dB[i] += grad_out[i];
            }
        }

        // grad_inp = W^T * grad_out
        for (uint32_t j = 0; j < l->in_features; ++j) {
            double acc = 0.0;
            for (uint32_t i = 0; i < l->out_features; ++i) {
                acc += l->W[i * l->in_features + j] * grad_out[i];
            }
            grad_inp[j] = acc;
        }
        break;

    case LAYER_SIGMOID:
        // dL/dy * sigmoid(x) * (1 - sigmoid(x))
        for (uint32_t i = 0; i < l->in_features; ++i) {
            grad_inp[i] = grad_out[i] * l->out[i] * (1.0 - l->out[i]);
        }
        break;

    case LAYER_RELU:
        // dL/dx = dL/dy where x > 0, else 0
        for (uint32_t i = 0; i < l->in_features; ++i) {
            grad_inp[i] = l->out[i] > 0.0 ? grad_out[i] : 0.0;
        }
        break;

    case LAYER_SOFTMAX: {
        // Jacobian: dL/dx_i = y_i * (dL/dy_i - sum_j dL/dy_j * y_j)
        double dot = 0.0;
        for (uint32_t i = 0; i < l->out_features; ++i) {
            dot += grad_out[i] * l->out[i];
        }
        for (uint32_t i = 0; i < l->out_features; ++i) {
            grad_inp[i] = l->out[i] * (grad_out[i] - dot);
        }
        break;
    }
    }
}

void Layer_zero_grad(Layer_t* l)
{
    if (l->type != LAYER_LINEAR) {
        return;
    }

    // W
    memset(l->dW, 0, sizeof(double) * l->out_features * l->in_features);
    // B
    if (l->bias) {
        memset(l->dB, 0, sizeof(double) * l->out_features);
    }
}

void Layer_step(Layer_t* l, double lr)
{
    if (l->type != LAYER_LINEAR) {
        return;
    }

    // W
    for (uint32_t i = 0; i < l->out_features * l->in_features; ++i) {
        l->W[i] -= lr * l->dW[i];
    }
    // B
    if (l->bias) {
        for (uint32_t i = 0; i < l->out_features; ++i) {
            l->B[i] -= lr * l->dB[i];
        }
    }
}

/*
 * Network
 */
Network_t* Network_new(Layer_t** layers, uint32_t num_layers)
{
    Network_t* net = (Network_t*)malloc(sizeof(Network_t));
    net->num_layers = num_layers;
    net->layers = (Layer_t**)malloc(sizeof(Layer_t*) * num_layers);
    memcpy(net->layers, layers, sizeof(Layer_t*) * num_layers);

    uint32_t maxf = 0;
    for (uint32_t i = 0; i < num_layers; ++i) {
        if (layers[i]->in_features > maxf) {
            maxf = layers[i]->in_features;
        }
        if (layers[i]->out_features > maxf) {
            maxf = layers[i]->out_features;
        }
    }

    // Buffers for forward/backward passes
    net->buf_a = (double*)calloc(maxf, sizeof(double));
    net->buf_b = (double*)calloc(maxf, sizeof(double));

    return net;
}
void Network_free(Network_t* net)
{
    for (uint32_t i = 0; i < net->num_layers; ++i) {
        Layer_free(net->layers[i]);
    }

    free(net->layers);
    free(net->buf_a);
    free(net->buf_b);
    free(net);
}

const double* Network_forward(Network_t* net, const double* x)
{
    const double* cur = x;
    for (uint32_t i = 0; i < net->num_layers; ++i) {
        cur = Layer_forward(net->layers[i], cur);
    }
    return cur;
}

void Network_backward(Network_t* net, const double* grad_out)
{
    double* a = net->buf_a;
    double* b = net->buf_b;
    double* tmp = NULL;

    memcpy(a, grad_out, sizeof(double) * net->layers[net->num_layers - 1]->out_features);

    for (int32_t i = (int32_t)net->num_layers - 1; i >= 0; --i) {
        Layer_backward(net->layers[i], a, b);  // reads grad_out=a, writes grad_inp=b
        tmp = a;
        a = b;
        b = tmp;
    }
}

void Network_zero_grad(Network_t* net)
{
    for (uint32_t i = 0; i < net->num_layers; ++i) {
        Layer_zero_grad(net->layers[i]);
    }
}

void Network_step(Network_t* net, double lr)
{
    for (uint32_t i = 0; i < net->num_layers; ++i) {
        Layer_step(net->layers[i], lr);
    }
}

/*
 * Losses
 */
double mse_loss(const double* y_pred, const double* y_true, uint32_t n, double* grad)
{
    double loss = 0.0;

    for (uint32_t i = 0; i < n; ++i) {
        double d = y_pred[i] - y_true[i];
        loss += d * d;
        grad[i] = 2.0 * d / (double)n;
    }

    return loss / (double)n;
}

double cross_entropy_loss(const double* y_pred, const double* y_true, uint32_t n, double* grad)
{
    double loss = 0.0;

    for (uint32_t i = 0; i < n; ++i) {
        double p = y_pred[i] < 1e-12 ? 1e-12 : y_pred[i];
        loss -= y_true[i] * log(p);
        grad[i] = -y_true[i] / p;
    }

    return loss;
}
