import torch
import torch.nn as nn

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim=5, model_dim=64, num_heads=4, num_layers=2, num_classes=3, dropout=0.1):
        super(TransformerClassifier, self).__init__()
        
        self.input_fc = nn.Linear(input_dim, model_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1,20, model_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=num_heads,dim_feedforward=128,batch_first=True, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pooling = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, num_classes)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_length, input_dim)
        x = self.input_fc(x) # (batch_size, seq_length, model_dim)
        x = x + self.pos_embedding  # add positional encoding
        x = self.transformer_encoder(x)  # (batch_size, seq_length, model_dim)
        x = x.transpose(1, 2) # (batch_size, model_dim, seq_length)
        x = self.pooling(x).squeeze(-1) # (batch_size, model_dim)
        x = self.classifier(x) # (batch_size, num_classes)
        return x