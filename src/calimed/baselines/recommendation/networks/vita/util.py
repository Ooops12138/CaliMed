"""Native VITA sequence utilities."""

import numpy as np
import torch


def sequence_output_process(output_logits, filter_token):
    """Generate the final correct sequence, output_logits represents the prob at each position, and filter_token represents SOS and END"""
    pind = np.argsort(output_logits, axis=-1)[
        :, ::-1
    ]  # Sort by probability in descending order at each position.

    out_list = []  # Generated results
    break_flag = False
    for i in range(len(pind)):
        # Sequentially traverse all values on pind.
        # Use break_flag to determine whether to exit the sentence generation loop.
        if break_flag:
            break
        # The results are sorted in descending order at each position.
        for j in range(pind.shape[1]):
            label = pind[i][j]
            # If SOS or END is encountered, it means the sentence is over.
            if label in filter_token:
                break_flag = True
                break
            # If an unseen value is encountered, continue generating.
            # Otherwise, look at the next drug with a higher probability.
            if label not in out_list:
                out_list.append(label)
                break
    y_pred_prob_tmp = []
    for idx, item in enumerate(out_list):
        y_pred_prob_tmp.append(output_logits[idx, item])
    # Sort all drugs in out_list by probability from high to low
    sorted_predict = [x for _, x in sorted(zip(y_pred_prob_tmp, out_list), reverse=True)]
    return out_list, sorted_predict


def output_flatten(
    labels,
    logits,
    seq_length,
    m_length_matrix,
    med_num,
    END_TOKEN,
    device,
    training=True,
    testing=False,
    max_len=20,
):
    """
    labels: [batch_size, visit_num, medication_num]
    logits: [batch_size, visit_num, max_med_num, medication_vocab_size]
    """
    # Unfold the final results from multiple dimensions
    batch_size, max_seq_length = labels.size()[:2]
    assert max_seq_length == max(seq_length)
    if training:
        whole_med_sum = sum(
            m_length_matrix[i][int(seq_length[i].item()) - 1] + 1 for i in range(batch_size)
        )

        # Unfold the results and then compute using library functions
        labels_flatten = torch.empty(whole_med_sum).to(device)
        logits_flatten = torch.empty(whole_med_sum, med_num).to(device)

        start_idx = 0
        for i in range(batch_size):  # For each batch,
            j = int(seq_length[i].item()) - 1
            for k in range(
                m_length_matrix[i][j] + 1
            ):  # m_length_matrix[i][j] represents the number of meds in the seq
                if k == m_length_matrix[i][j]:  # The last label is set as END_TOKEN
                    labels_flatten[start_idx] = END_TOKEN
                else:
                    labels_flatten[start_idx] = labels[i, j, k]
                logits_flatten[start_idx, :] = logits[i, j, k, :]
                start_idx += 1
        return labels_flatten, logits_flatten
    else:
        # Unfold the results based on adm and then compute using library functions
        labels_flatten = []
        logits_flatten = []

        for i in range(batch_size):  # For each batch,
            j = int(seq_length[i].item()) - 1
            labels_flatten.append(labels[i, j, : m_length_matrix[i][j]].detach().cpu().numpy())

            if testing:
                logits_flatten.append(
                    logits[j]
                )  # Beam search currently directly provides the predicted results.
            else:
                logits_flatten.append(
                    logits[i, j, :max_len, :].detach().cpu().numpy()
                )  # Note that the maximum length (max_len) is manually defined here.
        return labels_flatten, logits_flatten
