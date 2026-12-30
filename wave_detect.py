import torch
import math

################################ WaveDetect ################################

class WaveDetectWaveletTransform(torch.nn.Module):

    def __init__(self, wavelet="morl", num_scales=16, kernel_size=128):
        super().__init__()

        assert wavelet == "morl", \
            "Only Morlet wavelet is supported."

        self.num_scales = num_scales
        self.kernel_size = kernel_size

        self.register_buffer(
            "time",
            torch.linspace(-2, 2, steps=kernel_size)
        )

        self.sigma = 1.0
        self.freq0 = 5.0

        self.register_buffer(
            "scales",
            torch.linspace(1.0, num_scales, num_scales)
        )

    def morlet_wavelet(self, scale):
        t = self.time / scale

        wave = (
            torch.exp(
                -0.5 * (t / self.sigma) ** 2
            )
            * torch.cos(
                2 * math.pi * self.freq0 * t
            )
        )

        wave = wave / (wave.abs().sum() + 1e-6)

        return wave.view(1, 1, -1)

    def forward(
        self,
        token_probs,
        attention_mask=None
    ):

        B, T = token_probs.shape
        device = token_probs.device

        if attention_mask is not None:
            valid_lengths = attention_mask.sum(
                dim=1
            ).long()
        else:
            valid_lengths = torch.full(
                (B,),
                T,
                dtype=torch.long,
                device=device
            )

        responses = []

        for i in range(B):

            valid_len = valid_lengths[i].item()

            x_valid = token_probs[
                i,
                :valid_len
            ].unsqueeze(0).unsqueeze(0)

            res_list = []

            for s in self.scales:

                kernel = self.morlet_wavelet(
                    s.to(device)
                ).to(x_valid.dtype)

                pad = self.kernel_size // 2

                conv_real = torch.nn.functional.conv1d(
                    x_valid,
                    kernel,
                    padding=pad
                )

                res_list.append(conv_real)

            res = torch.stack(
                res_list,
                dim=2
            )

            # Restore original sequence length
            if valid_len < T:
                pad_size = T - valid_len

                res = torch.nn.functional.pad(
                    res,
                    (0, pad_size)
                )

            responses.append(res)

        responses = torch.cat(
            responses,
            dim=0
        )

        # Same as WaveDetect implementation
        energy = responses.abs()

        return energy