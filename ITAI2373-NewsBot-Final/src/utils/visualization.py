"""Topic plots suitable for an interactive notebook or a saved report."""

import matplotlib.pyplot as plt


def plot_topics(model, topic=None):
    """Plot counts for every cluster or document weights for a selected cluster."""
    fig, ax = plt.subplots(figsize=(8.0, 3.8), layout="constrained")
    if topic is None:
        counts = model.table.topic.value_counts().reindex(
            range(1, model.k + 1), fill_value=0
        )
        ax.barh(
            [f"{i}. " + ", ".join(model.terms[i - 1][:2]) for i in counts.index],
            counts,
            color="#216e72",
        )
        ax.set_xlabel("Briefs assigned to the topic")
    else:
        if topic < 1 or topic > model.k:
            raise ValueError("Topic number outside model range.")
        order = model.weights[:, topic - 1].argsort()[-6:]
        ax.barh(
            model.table.id.iloc[order], model.weights[order, topic - 1], color="#a34e38"
        )
        ax.set_xlabel("Normalized document weight")
    ax.set_title(model.method.upper() + " topic assignments")
    return fig


def plot_monthly(frame):
    """Plot observed months separately; keep missing months visibly absent."""
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    frame["mean_compound"].plot(kind="bar", ax=ax, color="#216e72")
    ax.set(
        ylabel="Mean English VADER compound",
        xlabel="Observed source month",
        title="Tone of archived briefs by month",
    )
    return fig
