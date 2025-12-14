import torch
import torch.nn as nn


input_size = 27
names_count = 2000
hidden_size = 128
output_size = 27
num_epochs = 2000
learning_rate = 1e-3
max_len = 11

torch.manual_seed(0)


class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.fc(out)
        return out


def generate_names(model: LSTMModel, init_letter: str, temp: float, max_len: int, num_names: int) -> list[str]:
    model.eval()
    
    init_letter = init_letter.lower()
    if init_letter == " ":
        init_idx = 0
    else:
        init_idx = ord(init_letter) - ord("a") + 1
            
    names = []
    for _ in range(num_names):
        token = [init_idx]
        one_hot = torch.zeros(1, 1, input_size)
        one_hot[0, 0, init_idx] = 1
        input_tensor = torch.tensor(one_hot)

        while max_len > len(token):
            with torch.no_grad():
                output = model(input_tensor)
            logits = output[0, -1]
            
            logits /= temp
            probs = torch.softmax(logits, dim=0)

            next_idx = torch.multinomial(probs, num_samples=1).item()

            if next_idx == 0:
                break

            token.append(next_idx)

            step_one_hot = torch.zeros(1, 1, input_size)
            step_one_hot[0, 0, next_idx] = 1
            input_tensor = torch.cat([input_tensor, step_one_hot], dim=1)

        name = "".join((" " if i == 0 else chr(i - 1 + ord("a"))) for i in token).strip()
        names.append(name)

    return names

if __name__ == "__main__":
    model = LSTMModel(input_size, hidden_size, output_size)
    state_dict = torch.load("LSTM.ZZZ", map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)

    init_letter = input("Enter the initial letter: ").strip().lower()
    # for temp in [0.001, 0.5, 1.0, 1.5, 10]:
    for temp in [1.5,]:
        new_names = generate_names(model, init_letter, temp=temp, max_len=max_len, num_names=20)
        print(f"\nNames starting with '{init_letter}' at temperature {temp}:")
        for i, name in enumerate(new_names, 1):
            print(f"{i:2d}: {name}")