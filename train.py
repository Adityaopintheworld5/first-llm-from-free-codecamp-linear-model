
epochs = 100

epoch_counts = []
loss_values = []
test_loss_values = []

for epoch in range(epochs):

    # TRAINING
    model_0.train()

    train_pred = model_0(train_X)

    train_loss = loss_fn(train_pred, train_y)

    optimizer.zero_grad()

    train_loss.backward()

    optimizer.step()

    # TESTING
    model_0.eval()

    with torch.inference_mode():

        test_pred = model_0(test_X)

        test_loss = loss_fn(test_pred, test_y)

    # DISPLAY RESULTS
    if epoch % 20 == 0:

        print(
            f"Epoch: {epoch} | "
            f"Train Loss: {train_loss.item():.4f} | "
            f"Test Loss: {test_loss.item():.4f}"
        )

        epoch_counts.append(epoch)

        loss_values.append(train_loss.item())

        test_loss_values.append(test_loss.item())

        plot_predictions(predictions=test_pred)
      
