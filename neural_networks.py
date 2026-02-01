from manim import *
import numpy as np

# Audio script with timestamps (in seconds)
AUDIO_SCRIPT = [
    (0.0, "Neural Networks are the foundation of modern deep learning."),
    (5.0, "Let's start with a single neuron, the basic building block."),
    (10.0, "A neuron takes multiple inputs, each multiplied by a weight."),
    (16.0, "These weighted inputs are summed together with a bias term."),
    (22.0, "The sum passes through an activation function to produce the output."),
    (28.0, "Common activation functions include sigmoid, tanh, and ReLU."),
    (34.0, "Now let's build a neural network by connecting multiple neurons."),
    (40.0, "The input layer receives the raw data."),
    (45.0, "Hidden layers learn intermediate representations."),
    (50.0, "The output layer produces the final prediction."),
    (55.0, "During forward propagation, data flows from input to output."),
    (62.0, "The network computes a prediction for each input."),
    (68.0, "We measure the error using a loss function."),
    (74.0, "Backpropagation computes gradients of the loss with respect to each weight."),
    (82.0, "Gradient descent updates the weights to minimize the loss."),
    (90.0, "This process repeats until the network learns the desired mapping."),
    (98.0, "Neural networks can approximate any continuous function."),
]


class NeuralNetworks(Scene):
    def construct(self):
        # ===== TITLE (0-5s) =====
        title = Text("Neural Networks", font_size=56, weight=BOLD)
        subtitle = Text("The Building Blocks of Deep Learning", font_size=28, color=GRAY)
        subtitle.next_to(title, DOWN, buff=0.4)

        self.play(Write(title), run_time=2)
        self.play(FadeIn(subtitle), run_time=1)
        self.wait(2)

        self.play(
            title.animate.scale(0.4).to_corner(UL, buff=0.3),
            FadeOut(subtitle),
            run_time=1
        )

        # ===== SINGLE NEURON (5-28s) =====
        neuron_title = Text("The Neuron", font_size=24, color=BLUE)
        neuron_title.to_edge(UP, buff=0.5)
        self.play(Write(neuron_title), run_time=1)

        # Create a single neuron visualization
        neuron_circle = Circle(radius=0.5, color=BLUE, fill_opacity=0.3)
        neuron_circle.shift(RIGHT * 0.5)

        # Input nodes
        inputs = VGroup()
        input_labels = VGroup()
        input_arrows = VGroup()
        weight_labels = VGroup()

        input_names = ["x_1", "x_2", "x_3"]
        for i, name in enumerate(input_names):
            y_pos = 1.5 - i * 1.5
            input_dot = Dot(point=LEFT * 3 + UP * y_pos, color=GREEN, radius=0.15)
            input_label = MathTex(name, font_size=24).next_to(input_dot, LEFT, buff=0.2)
            arrow = Arrow(
                input_dot.get_right(),
                neuron_circle.get_left() + UP * (0.3 - i * 0.3),
                buff=0.1,
                color=WHITE,
                stroke_width=2
            )
            weight = MathTex(f"w_{i+1}", font_size=20, color=YELLOW)
            weight.move_to(arrow.get_center() + UP * 0.25)

            inputs.add(input_dot)
            input_labels.add(input_label)
            input_arrows.add(arrow)
            weight_labels.add(weight)

        # Bias
        bias_label = MathTex("+b", font_size=22, color=ORANGE)
        bias_label.next_to(neuron_circle, UP, buff=0.15)

        # Output arrow
        output_arrow = Arrow(
            neuron_circle.get_right(),
            neuron_circle.get_right() + RIGHT * 1.5,
            buff=0.1,
            color=WHITE,
            stroke_width=2
        )
        output_label = MathTex("y", font_size=24, color=RED)
        output_label.next_to(output_arrow, RIGHT, buff=0.15)

        # Animate neuron construction
        self.play(
            LaggedStart(*[GrowFromCenter(dot) for dot in inputs], lag_ratio=0.2),
            LaggedStart(*[Write(label) for label in input_labels], lag_ratio=0.2),
            run_time=2
        )
        self.wait(1)

        self.play(Create(neuron_circle), run_time=1)
        self.play(
            LaggedStart(*[GrowArrow(arrow) for arrow in input_arrows], lag_ratio=0.15),
            run_time=1.5
        )
        self.play(
            LaggedStart(*[Write(w) for w in weight_labels], lag_ratio=0.15),
            run_time=1.5
        )
        self.wait(1)

        self.play(Write(bias_label), run_time=0.8)
        self.wait(1)

        # Show summation equation
        sum_eq = MathTex(
            r"z = \sum_{i} w_i x_i + b",
            font_size=26
        ).to_edge(RIGHT, buff=1).shift(UP * 1.5)
        self.play(Write(sum_eq), run_time=1.5)
        self.wait(1)

        # Activation function
        self.play(GrowArrow(output_arrow), Write(output_label), run_time=1)

        activation_eq = MathTex(
            r"y = \sigma(z)",
            font_size=26
        ).next_to(sum_eq, DOWN, buff=0.4)
        self.play(Write(activation_eq), run_time=1)
        self.wait(2)

        # Show activation functions
        activation_title = Text("Activation Functions", font_size=20, color=YELLOW)
        activation_title.next_to(activation_eq, DOWN, buff=0.5)

        activations = VGroup(
            MathTex(r"\text{Sigmoid: } \sigma(z) = \frac{1}{1+e^{-z}}", font_size=18),
            MathTex(r"\text{ReLU: } \sigma(z) = \max(0, z)", font_size=18),
            MathTex(r"\text{Tanh: } \sigma(z) = \tanh(z)", font_size=18),
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        activations.next_to(activation_title, DOWN, buff=0.3)

        self.play(Write(activation_title), run_time=0.8)
        self.play(Write(activations), run_time=2)
        self.wait(3)

        # Clean up for network
        single_neuron_group = VGroup(
            inputs, input_labels, input_arrows, weight_labels,
            neuron_circle, bias_label, output_arrow, output_label,
            sum_eq, activation_eq, activation_title, activations, neuron_title
        )
        self.play(FadeOut(single_neuron_group), run_time=1)

        # ===== NEURAL NETWORK (34-55s) =====
        network_title = Text("Neural Network Architecture", font_size=24, color=BLUE)
        network_title.to_edge(UP, buff=0.5)
        self.play(Write(network_title), run_time=1)

        # Create network layers
        layer_sizes = [3, 4, 4, 2]
        layer_names = ["Input", "Hidden 1", "Hidden 2", "Output"]
        layer_colors = [GREEN, BLUE, BLUE, RED]

        layers = []
        all_neurons = VGroup()

        x_positions = [-4, -1.3, 1.3, 4]

        for layer_idx, (size, x_pos) in enumerate(zip(layer_sizes, x_positions)):
            layer = VGroup()
            y_start = (size - 1) * 0.6 / 2
            for i in range(size):
                y_pos = y_start - i * 0.6
                neuron = Circle(
                    radius=0.25,
                    color=layer_colors[layer_idx],
                    fill_opacity=0.4
                )
                neuron.move_to(RIGHT * x_pos + UP * y_pos)
                layer.add(neuron)
                all_neurons.add(neuron)
            layers.append(layer)

        # Layer labels
        layer_labels = VGroup()
        for idx, (layer, name, x_pos) in enumerate(zip(layers, layer_names, x_positions)):
            label = Text(name, font_size=16)
            label.next_to(layer, DOWN, buff=0.3)
            layer_labels.add(label)

        # Animate layers appearing
        self.play(
            LaggedStart(*[Create(n) for n in layers[0]], lag_ratio=0.1),
            Write(layer_labels[0]),
            run_time=1.5
        )
        self.wait(2)

        self.play(
            LaggedStart(*[Create(n) for n in layers[1]], lag_ratio=0.1),
            LaggedStart(*[Create(n) for n in layers[2]], lag_ratio=0.1),
            Write(layer_labels[1]),
            Write(layer_labels[2]),
            run_time=2
        )
        self.wait(2)

        self.play(
            LaggedStart(*[Create(n) for n in layers[3]], lag_ratio=0.1),
            Write(layer_labels[3]),
            run_time=1.5
        )
        self.wait(2)

        # Create connections
        all_connections = VGroup()
        for l in range(len(layers) - 1):
            for n1 in layers[l]:
                for n2 in layers[l + 1]:
                    line = Line(
                        n1.get_right(),
                        n2.get_left(),
                        stroke_width=1,
                        stroke_opacity=0.3,
                        color=WHITE
                    )
                    all_connections.add(line)

        self.play(Create(all_connections), run_time=2)
        self.wait(2)

        # ===== FORWARD PROPAGATION (55-68s) =====
        forward_label = Text("Forward Propagation", font_size=22, color=YELLOW)
        forward_label.next_to(network_title, DOWN, buff=0.3)
        self.play(Write(forward_label), run_time=1)

        # Animate data flowing through network
        for layer_idx in range(len(layers)):
            self.play(
                *[n.animate.set_fill(YELLOW, opacity=0.8) for n in layers[layer_idx]],
                run_time=0.8
            )
            self.wait(0.3)
            if layer_idx < len(layers) - 1:
                self.play(
                    *[n.animate.set_fill(layer_colors[layer_idx], opacity=0.4) for n in layers[layer_idx]],
                    run_time=0.4
                )

        self.play(
            *[n.animate.set_fill(RED, opacity=0.4) for n in layers[-1]],
            run_time=0.5
        )
        self.wait(2)

        # Show prediction
        pred_label = MathTex(r"\hat{y}", font_size=28, color=RED)
        pred_label.next_to(layers[-1], RIGHT, buff=0.5)
        pred_arrow = Arrow(layers[-1].get_right(), pred_label.get_left(), buff=0.1, color=RED)
        self.play(GrowArrow(pred_arrow), Write(pred_label), run_time=1)
        self.wait(2)

        self.play(FadeOut(forward_label), run_time=0.5)

        # ===== LOSS FUNCTION (68-82s) =====
        loss_title = Text("Loss Function", font_size=22, color=RED)
        loss_title.next_to(network_title, DOWN, buff=0.3)
        self.play(Write(loss_title), run_time=1)

        loss_eq = MathTex(
            r"\mathcal{L} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2",
            font_size=26
        )
        loss_eq.to_edge(DOWN, buff=1)

        self.play(Write(loss_eq), run_time=2)
        self.wait(3)

        # Backpropagation
        self.play(FadeOut(loss_title), run_time=0.5)
        backprop_title = Text("Backpropagation", font_size=22, color=ORANGE)
        backprop_title.next_to(network_title, DOWN, buff=0.3)
        self.play(Write(backprop_title), run_time=1)

        # Animate gradient flow backwards
        gradient_eq = MathTex(
            r"\frac{\partial \mathcal{L}}{\partial w} = \text{chain rule}",
            font_size=24,
            color=ORANGE
        )
        gradient_eq.next_to(loss_eq, UP, buff=0.4)
        self.play(Write(gradient_eq), run_time=1.5)

        # Highlight connections going backward
        for layer_idx in range(len(layers) - 1, -1, -1):
            self.play(
                *[n.animate.set_stroke(ORANGE, width=3) for n in layers[layer_idx]],
                run_time=0.6
            )
            self.wait(0.2)

        self.wait(2)

        # Reset neuron strokes
        self.play(
            *[n.animate.set_stroke(layer_colors[i], width=2)
              for i, layer in enumerate(layers) for n in layer],
            run_time=0.5
        )

        # ===== GRADIENT DESCENT (82-98s) =====
        self.play(FadeOut(backprop_title), FadeOut(gradient_eq), run_time=0.5)

        gd_title = Text("Gradient Descent", font_size=22, color=GREEN)
        gd_title.next_to(network_title, DOWN, buff=0.3)
        self.play(Write(gd_title), run_time=1)

        update_eq = MathTex(
            r"w \leftarrow w - \eta \frac{\partial \mathcal{L}}{\partial w}",
            font_size=28,
            color=GREEN
        )
        update_eq.next_to(loss_eq, UP, buff=0.4)
        self.play(Write(update_eq), run_time=2)
        self.wait(2)

        # Show learning rate
        lr_label = MathTex(r"\eta = \text{learning rate}", font_size=22)
        lr_label.next_to(update_eq, UP, buff=0.3)
        self.play(Write(lr_label), run_time=1)
        self.wait(3)

        # Training loop visualization
        training_text = Text("Repeat until convergence", font_size=20, color=YELLOW)
        training_text.next_to(lr_label, UP, buff=0.3)
        self.play(Write(training_text), run_time=1)
        self.wait(4)

        # ===== FINAL MESSAGE (98-105s) =====
        self.play(
            FadeOut(gd_title), FadeOut(update_eq), FadeOut(lr_label),
            FadeOut(training_text), FadeOut(loss_eq),
            run_time=1
        )

        final_box = RoundedRectangle(
            width=6, height=1, corner_radius=0.12,
            color=BLUE, fill_opacity=0.15
        )
        final_text = Text(
            "Universal Function Approximators",
            font_size=24,
            color=BLUE
        )
        final_group = VGroup(final_box, final_text)
        final_group.to_edge(DOWN, buff=0.8)

        self.play(Create(final_box), Write(final_text), run_time=2)
        self.wait(4)

        # ===== FADE OUT =====
        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=2)

        # End card
        end_title = Text("Neural Networks", font_size=52, weight=BOLD)
        end_eq = MathTex(r"y = f(Wx + b)", font_size=38)
        end_eq.next_to(end_title, DOWN, buff=0.4)

        self.play(Write(end_title), run_time=1.5)
        self.play(Write(end_eq), run_time=1.5)
        self.wait(2)


if __name__ == "__main__":
    pass
