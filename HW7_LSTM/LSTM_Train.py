import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


input_size = 27
hidden_size = 128
output_size = 27
num_epochs = 5000
learning_rate = 1e-3

torch.manual_seed(0)


def one_hot_encoding(name: str, max_len: int, input_size: int) -> torch.Tensor:
    one_hot = torch.zeros(max_len, input_size)
    for i, char in enumerate(name):
        if char == " ":
            idx = 0 # EON
        else:
            idx = ord(char) - ord('a') + 1
            if idx < 0 or idx > 26:
                idx = 0
        one_hot[i, idx] = 1
    return one_hot


def process_data(names: list[str], max_len: int, names_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    X = torch.zeros((names_count, max_len, input_size))
    Y = torch.zeros((names_count, max_len), dtype=torch.long)
    for idx_name, name in enumerate(names):
        padded = name + " " * (max_len - len(name))
        x_token = one_hot_encoding(name=padded, max_len=max_len, input_size=input_size)
        
        y_token = [0] * max_len
        shifted = padded[1:] + " " # shift left by 1 until the end of the name (12 times)
        for i, char in enumerate(shifted):
            if char == " ":
                idx = 0
            else:
                idx = ord(char) - ord("a") + 1
                if idx < 0 or idx > 26:
                    idx = 0
            y_token[i] = idx

        X[idx_name] = x_token
        Y[idx_name] = torch.tensor(y_token, dtype=torch.long)
        
    return X, Y


class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.fc(out)
        return out


def train_model(X: torch.Tensor, Y: torch.Tensor, input_size: int, hidden_size: int, output_size: int, num_epochs: int) -> list[float]:
    model = LSTMModel(input_size, hidden_size, output_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_loss = []
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        
        d = model(X)
        
        loss = criterion(d.reshape(-1, output_size), Y.reshape(-1))
        loss.backward()
        train_loss.append(loss.item())
        
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1} of {num_epochs} Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), "LSTM.ZZZ")
    
    return train_loss


if __name__ == "__main__":
    with open("names.txt", "r") as f:
        names = f.readlines()
    names = [name.strip().lower() for name in names]

    max_len = max(len(name) for name in names) + 1 # EON
    print(f"Max length of names in dataset: {max_len}")
    names_count = len(names)
    print(f"Total names in dataset: {names_count}")
    
    X, Y = process_data(names, max_len, names_count)
    
    print(f"Starting name:{names[0]}\n{X[0]}")
    
    train_loss = train_model(X, Y, input_size, hidden_size, output_size, num_epochs)
    
    plt.figure()
    plt.plot(range(1, num_epochs + 1), train_loss)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("Loss vs Epochs")
    plt.grid(True)
    # plt.savefig("train_loss_per_epoch.png")
    plt.show()
