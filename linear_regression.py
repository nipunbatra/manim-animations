from manim import *
import numpy as np

# Audio script with timestamps (in seconds) - extended for better pacing
AUDIO_SCRIPT = [
    (0.0, "Linear Regression is a fundamental technique in machine learning."),
    (4.5, "We start with data points, each having an x and y value."),
    (10.0, "Our goal is to find the best fitting line through these points."),
    (16.0, "A line is defined by two parameters: slope and intercept."),
    (22.0, "We write this as y equals theta zero plus theta one times x."),
    (28.0, "But how do we know which line is best?"),
    (33.0, "We define a loss function that measures the error."),
    (39.0, "The loss is the sum of squared differences between actual and predicted values."),
    (48.0, "Let's try different parameter values and see the loss."),
    (54.0, "With these parameters, the loss is quite high."),
    (62.0, "Trying another set of parameters. Still not optimal."),
    (70.0, "And one more attempt. Getting closer."),
    (78.0, "The optimal parameters minimize the loss function."),
    (85.0, "Here's our best fit line with the minimum loss."),
    (93.0, "The red dashed lines show the residuals, the errors we're minimizing."),
    (102.0, "Linear regression finds the parameters that minimize this total squared error."),
    (110.0, "This is the foundation of many machine learning algorithms."),
]


class LinearRegression(Scene):
    def construct(self):
        # Generate data
        np.random.seed(42)
        x_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
        y_data = 0.8 * x_data + 1 + np.random.normal(0, 0.8, len(x_data))

        # Calculate optimal parameters
        slope, intercept = np.polyfit(x_data, y_data, 1)

        def compute_loss(m, b):
            y_pred = m * x_data + b
            return np.sum((y_data - y_pred) ** 2)

        # ===== TITLE (0-4.5s) =====
        title = Text("Linear Regression", font_size=56, weight=BOLD)
        subtitle = Text("Finding the Best Fit", font_size=32, color=GRAY)
        subtitle.next_to(title, DOWN, buff=0.4)

        self.play(Write(title), run_time=2)
        self.play(FadeIn(subtitle), run_time=1)
        self.wait(1.5)

        # ===== SETUP LAYOUT (4.5-10s) =====
        self.play(
            title.animate.scale(0.4).to_corner(UL, buff=0.3),
            FadeOut(subtitle),
            run_time=1
        )

        # Create axes - centered more, smaller to leave room
        axes = Axes(
            x_range=[0, 10, 2],
            y_range=[0, 10, 2],
            x_length=5.5,
            y_length=4,
            axis_config={"include_numbers": True, "font_size": 18},
            tips=True,
        ).shift(LEFT * 2.8 + DOWN * 0.3)

        x_label = MathTex("x", font_size=22).next_to(axes.x_axis.get_end(), RIGHT, buff=0.1)
        y_label = MathTex("y", font_size=22).next_to(axes.y_axis.get_end(), UP, buff=0.1)

        self.play(Create(axes), Write(x_label), Write(y_label), run_time=2)

        # Data points
        dots = VGroup()
        for x, y in zip(x_data, y_data):
            dot = Dot(axes.c2p(x, y), color=BLUE, radius=0.07)
            dots.add(dot)

        data_label = Text("Data Points", font_size=20, color=BLUE)
        data_label.next_to(axes, UP, buff=0.15)

        self.play(Write(data_label), run_time=0.5)
        self.play(
            LaggedStart(*[GrowFromCenter(dot) for dot in dots], lag_ratio=0.12),
            run_time=2.5
        )
        self.wait(1.5)

        # ===== GOAL (10-16s) =====
        goal_box = RoundedRectangle(
            width=4.5, height=0.7, corner_radius=0.12,
            color=YELLOW, fill_opacity=0.1
        )
        goal_text = Text("Goal: Find the best fitting line", font_size=22, color=YELLOW)
        goal_group = VGroup(goal_box, goal_text)
        goal_group.next_to(axes, DOWN, buff=0.3)

        self.play(Create(goal_box), Write(goal_text), run_time=2)
        self.wait(3)
        self.play(FadeOut(goal_group), FadeOut(data_label), run_time=1)

        # ===== LINE EQUATION (16-28s) =====
        # Right panel for equations - narrower, positioned carefully
        eq_panel_bg = RoundedRectangle(
            width=4, height=5.5, corner_radius=0.15,
            color=GRAY, fill_opacity=0.05, stroke_width=1
        ).to_edge(RIGHT, buff=0.2).shift(DOWN * 0.2)

        self.play(FadeIn(eq_panel_bg), run_time=0.5)

        line_title = Text("Line Equation", font_size=18, color=WHITE)
        line_title.next_to(eq_panel_bg.get_top(), DOWN, buff=0.25)

        line_eq = MathTex(r"y = \theta_0 + \theta_1 x", font_size=26)
        line_eq.next_to(line_title, DOWN, buff=0.3)

        param_box = VGroup(
            MathTex(r"\theta_0", font_size=22, color=YELLOW),
            Text("= intercept", font_size=16),
        ).arrange(RIGHT, buff=0.08)

        param_box2 = VGroup(
            MathTex(r"\theta_1", font_size=22, color=YELLOW),
            Text("= slope", font_size=16),
        ).arrange(RIGHT, buff=0.08)

        params = VGroup(param_box, param_box2).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        params.next_to(line_eq, DOWN, buff=0.35)

        self.play(Write(line_title), run_time=1)
        self.wait(1)
        self.play(Write(line_eq), run_time=2)
        self.wait(2)
        self.play(Write(params), run_time=2)
        self.wait(3)

        # ===== LOSS FUNCTION (28-48s) =====
        question = Text("Which line is best?", font_size=22, color=YELLOW)
        question.next_to(params, DOWN, buff=0.5)
        self.play(Write(question), run_time=1.5)
        self.wait(3)
        self.play(FadeOut(question), run_time=0.5)

        # Loss function definition
        loss_title = Text("Loss Function", font_size=18, color=RED)
        loss_title.next_to(params, DOWN, buff=0.4)

        loss_eq = MathTex(
            r"\mathcal{L}(\theta) = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2",
            font_size=22
        )
        loss_eq.next_to(loss_title, DOWN, buff=0.2)

        loss_expanded = MathTex(
            r"= \sum (y_i - \theta_0 - \theta_1 x_i)^2",
            font_size=20
        )
        loss_expanded.next_to(loss_eq, DOWN, buff=0.2)

        self.play(Write(loss_title), run_time=1)
        self.wait(1)
        self.play(Write(loss_eq), run_time=2.5)
        self.wait(2)
        self.play(Write(loss_expanded), run_time=2.5)
        self.wait(2)

        # ===== TRY DIFFERENT LINES (48-78s) =====
        # Loss value display
        loss_value_group = VGroup(
            MathTex(r"\mathcal{L} = ", font_size=24),
            DecimalNumber(0, num_decimal_places=1, font_size=24, color=RED)
        ).arrange(RIGHT, buff=0.08)
        loss_value_group.next_to(loss_expanded, DOWN, buff=0.3)

        loss_value = loss_value_group[1]

        self.play(Write(loss_value_group[0]), FadeIn(loss_value), run_time=1)
        self.wait(2)

        # Different parameter sets to try
        param_sets = [
            (0.3, 2.0, YELLOW, "Too flat"),
            (1.2, 0.0, ORANGE, "Too steep"),
            (0.5, 3.5, PURPLE, "Wrong intercept"),
        ]

        current_line = None
        current_label = None

        for m, b, color, description in param_sets:
            loss = compute_loss(m, b)

            # Create line
            line_func = lambda x, m=m, b=b: m * x + b
            new_line = axes.plot(line_func, x_range=[0, 10], color=color, stroke_width=3)

            # Label for line
            line_label = Text(description, font_size=18, color=color)
            line_label.next_to(axes, UP, buff=0.15)

            if current_line is None:
                self.play(
                    Create(new_line),
                    Write(line_label),
                    loss_value.animate.set_value(loss),
                    run_time=2
                )
                current_line = new_line
                current_label = line_label
            else:
                self.play(
                    ReplacementTransform(current_line, new_line),
                    ReplacementTransform(current_label, line_label),
                    loss_value.animate.set_value(loss),
                    run_time=2
                )
                current_line = new_line
                current_label = line_label

            self.wait(5)

        # ===== BEST FIT LINE (78-93s) =====
        optimal_loss = compute_loss(slope, intercept)

        best_line = axes.plot(
            lambda x: slope * x + intercept,
            x_range=[0, 10],
            color=GREEN,
            stroke_width=4
        )

        best_label = Text("Optimal Fit", font_size=18, color=GREEN)
        best_label.next_to(axes, UP, buff=0.15)

        # Show optimal parameters
        optimal_params = MathTex(
            rf"\theta^* = [{intercept:.2f}, {slope:.2f}]",
            font_size=20,
            color=GREEN
        )
        optimal_params.next_to(loss_value_group, DOWN, buff=0.25)

        self.play(
            ReplacementTransform(current_line, best_line),
            ReplacementTransform(current_label, best_label),
            loss_value.animate.set_value(optimal_loss),
            run_time=2
        )
        self.wait(1)
        self.play(Write(optimal_params), run_time=1.5)
        self.wait(3)

        # Highlight the best fit
        self.play(
            best_line.animate.set_stroke(width=6),
            Flash(best_line.get_center(), color=GREEN, line_length=0.3),
            run_time=1
        )
        self.wait(2)

        # ===== RESIDUALS (93-102s) =====
        residuals_title = Text("Residuals", font_size=18, color=RED)
        residuals_title.next_to(axes, UP, buff=0.15).shift(RIGHT * 1.5)

        # Create residual lines fresh using the data
        residual_lines = VGroup()
        for i in range(len(x_data)):
            x = x_data[i]
            y = y_data[i]
            y_pred = slope * x + intercept
            res_line = Line(
                axes.c2p(x, y),
                axes.c2p(x, y_pred),
                color=RED,
                stroke_width=3
            )
            residual_lines.add(res_line)

        self.play(FadeOut(best_label), run_time=0.3)
        self.play(Write(residuals_title), run_time=0.5)
        self.play(
            LaggedStart(*[Create(line) for line in residual_lines], lag_ratio=0.12),
            run_time=2.5
        )
        self.wait(5)

        # ===== FINAL MESSAGE (102-115s) =====
        self.play(
            FadeOut(residual_lines),
            FadeOut(residuals_title),
            run_time=1
        )

        # Final equation
        final_box = RoundedRectangle(
            width=5, height=1, corner_radius=0.12,
            color=GREEN, fill_opacity=0.15
        )
        final_eq = MathTex(
            r"\theta^* = \arg\min_\theta \mathcal{L}(\theta)",
            font_size=28,
            color=GREEN
        )
        final_group = VGroup(final_box, final_eq)
        final_group.next_to(axes, DOWN, buff=0.4)

        self.play(Create(final_box), Write(final_eq), run_time=2.5)
        self.wait(4)

        summary = Text("Minimize squared errors to find the best fit", font_size=18)
        summary.next_to(final_group, DOWN, buff=0.25)
        self.play(Write(summary), run_time=2)
        self.wait(4)

        # ===== FADE OUT (115-120s) =====
        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=2)

        # End card
        end_title = Text("Linear Regression", font_size=52, weight=BOLD)
        end_eq = MathTex(r"\hat{y} = \theta_0 + \theta_1 x", font_size=38)
        end_eq.next_to(end_title, DOWN, buff=0.4)

        self.play(Write(end_title), run_time=1.5)
        self.play(Write(end_eq), run_time=1.5)
        self.wait(2)


if __name__ == "__main__":
    pass
