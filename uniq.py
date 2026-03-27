 def test_model(model, X_test, y_test):
        test_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, test_pred)
        print(f"Model test accuracy: {test_acc:.4f}")
        return test_acc
    def test_model_accuracy(model, X_test, y_test):
        test_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, test_pred)
        return test_acc
    def test_model_precision(model, X_test, y_test):
        test_pred = model.predict(X_test)
        test_precision = precision_score(y_test, test_pred)