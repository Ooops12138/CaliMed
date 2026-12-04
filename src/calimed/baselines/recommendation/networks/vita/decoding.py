"""Native VITA greedy selection and beam inference."""

import torch

from .beam import Beam
from .data_loader_new import pad_num_replace


def eval_recommend_batch(model, batch_data, device, TOKENS, args):
    END_TOKEN, DIAG_PAD_TOKEN, PROC_PAD_TOKEN, MED_PAD_TOKEN, SOS_TOKEN = TOKENS

    (
        diseases,
        procedures,
        medications,
        seq_length,
        d_length_matrix,
        p_length_matrix,
        m_length_matrix,
        d_mask_matrix,
        p_mask_matrix,
        m_mask_matrix,
        dec_disease,
        stay_disease,
        dec_disease_mask,
        stay_disease_mask,
        dec_proc,
        stay_proc,
        dec_proc_mask,
        stay_proc_mask,
    ) = batch_data
    # continue
    # Replace padding values according to the vocab
    diseases = pad_num_replace(diseases, -1, DIAG_PAD_TOKEN).to(device)
    procedures = pad_num_replace(procedures, -1, PROC_PAD_TOKEN).to(device)
    dec_disease = pad_num_replace(dec_disease, -1, DIAG_PAD_TOKEN).to(device)
    stay_disease = pad_num_replace(stay_disease, -1, DIAG_PAD_TOKEN).to(device)
    dec_proc = pad_num_replace(dec_proc, -1, PROC_PAD_TOKEN).to(device)
    stay_proc = pad_num_replace(stay_proc, -1, PROC_PAD_TOKEN).to(device)
    medications = medications.to(device)
    m_mask_matrix = m_mask_matrix.to(device)
    d_mask_matrix = d_mask_matrix.to(device)
    p_mask_matrix = p_mask_matrix.to(device)
    dec_disease_mask = dec_disease_mask.to(device)
    stay_disease_mask = stay_disease_mask.to(device)
    dec_proc_mask = dec_proc_mask.to(device)
    stay_proc_mask = stay_proc_mask.to(device)

    batch_size = medications.size(0)
    max_visit_num = medications.size(1)
    (
        input_disease_embdding,
        encoded_medication,
        cross_visit_scores,
        last_seq_medication,
        last_m_mask,
        drug_memory,
        count,
        people,
    ) = model.encode(
        diseases,
        procedures,
        medications,
        d_mask_matrix,
        p_mask_matrix,
        m_mask_matrix,
        seq_length,
        dec_disease,
        stay_disease,
        dec_disease_mask,
        stay_disease_mask,
        dec_proc,
        stay_proc,
        dec_proc_mask,
        stay_proc_mask,
        max_len=20,
    )

    partial_input_medication = torch.full((batch_size, max_visit_num, 1), SOS_TOKEN).to(device)
    parital_logits = None
    cross_visit_scores_numpy = cross_visit_scores.cpu().detach().numpy

    for i in range(args.max_len):
        partial_input_med_num = partial_input_medication.size(2)
        partial_m_mask_matrix = torch.zeros(
            (batch_size, max_visit_num, partial_input_med_num), device=device
        ).float()

        parital_logits = model.decode(
            partial_input_medication,
            input_disease_embdding,
            encoded_medication,
            last_seq_medication,
            cross_visit_scores,
            d_mask_matrix,
            p_mask_matrix,
            partial_m_mask_matrix,
            last_m_mask,
            drug_memory,
        )
        _, next_medication = torch.topk(parital_logits[:, :, -1, :], 1, dim=-1)
        partial_input_medication = torch.cat([partial_input_medication, next_medication], dim=-1)

    return parital_logits, people, cross_visit_scores_numpy


def test_recommend_batch(model, batch_data, device, TOKENS, ddi_adj, args):
    END_TOKEN, DIAG_PAD_TOKEN, PROC_PAD_TOKEN, MED_PAD_TOKEN, SOS_TOKEN = TOKENS

    (
        diseases,
        procedures,
        medications,
        seq_length,
        d_length_matrix,
        p_length_matrix,
        m_length_matrix,
        d_mask_matrix,
        p_mask_matrix,
        m_mask_matrix,
        dec_disease,
        stay_disease,
        dec_disease_mask,
        stay_disease_mask,
        dec_proc,
        stay_proc,
        dec_proc_mask,
        stay_proc_mask,
    ) = batch_data
    # continue
    # Replace padding values according to the vocab
    diseases = pad_num_replace(diseases, -1, DIAG_PAD_TOKEN).to(device)
    procedures = pad_num_replace(procedures, -1, PROC_PAD_TOKEN).to(device)
    dec_disease = pad_num_replace(dec_disease, -1, DIAG_PAD_TOKEN).to(device)
    stay_disease = pad_num_replace(stay_disease, -1, DIAG_PAD_TOKEN).to(device)
    dec_proc = pad_num_replace(dec_proc, -1, PROC_PAD_TOKEN).to(device)
    stay_proc = pad_num_replace(stay_proc, -1, PROC_PAD_TOKEN).to(device)
    medications = medications.to(device)
    m_mask_matrix = m_mask_matrix.to(device)
    d_mask_matrix = d_mask_matrix.to(device)
    p_mask_matrix = p_mask_matrix.to(device)
    dec_disease_mask = dec_disease_mask.to(device)
    stay_disease_mask = stay_disease_mask.to(device)
    dec_proc_mask = dec_proc_mask.to(device)
    stay_proc_mask = stay_proc_mask.to(device)

    batch_size = medications.size(0)
    visit_num = medications.size(1)

    (
        input_disease_embdding,
        encoded_medication,
        cross_visit_scores,
        last_seq_medication,
        last_m_mask,
        drug_memory,
        count,
        gumbel_pick_index,
    ) = model.encode(
        diseases,
        procedures,
        medications,
        d_mask_matrix,
        p_mask_matrix,
        m_mask_matrix,
        seq_length,
        dec_disease,
        stay_disease,
        dec_disease_mask,
        stay_disease_mask,
        dec_proc,
        stay_proc,
        dec_proc_mask,
        stay_proc_mask,
        max_len=20,
    )
    cross_visit_scores_numpy = cross_visit_scores.cpu().detach().numpy()

    # Declare a beam for each sample
    # Here, for the sake of simplicity, we assume batch_size must be 1
    assert batch_size == 1
    # For visit_num batches
    beams = [
        Beam(args.beam_size, MED_PAD_TOKEN, SOS_TOKEN, END_TOKEN, ddi_adj, device)
        for _ in range(visit_num)
    ]

    # Construct decode inputs, repeating data beam_size times for each visit.
    input_disease_embdding = input_disease_embdding.repeat_interleave(args.beam_size, dim=0)

    encoded_medication = encoded_medication.repeat_interleave(args.beam_size, dim=0)
    last_seq_medication = last_seq_medication.repeat_interleave(args.beam_size, dim=0)
    cross_visit_scores = cross_visit_scores.repeat_interleave(args.beam_size, dim=0)

    d_mask_matrix = d_mask_matrix.repeat_interleave(args.beam_size, dim=0)
    p_mask_matrix = p_mask_matrix.repeat_interleave(args.beam_size, dim=0)
    last_m_mask = last_m_mask.repeat_interleave(args.beam_size, dim=0)

    for i in range(args.max_len):
        len_dec_seq = i + 1
        dec_partial_inputs = torch.cat(
            [b.get_current_state().unsqueeze(dim=1) for b in beams], dim=1
        )

        partial_m_mask_matrix = torch.zeros(
            (args.beam_size, visit_num, len_dec_seq), device=device
        ).float()

        # parital_logits: (beam_size, visit_sum, len_dec_seq, all_med_num)
        parital_logits = model.decode(
            dec_partial_inputs,
            input_disease_embdding,
            encoded_medication,
            last_seq_medication,
            cross_visit_scores,
            d_mask_matrix,
            p_mask_matrix,
            partial_m_mask_matrix,
            last_m_mask,
            drug_memory,
        )

        # word_lk: (beam_size, visit_sum, all_med_num)
        word_lk = parital_logits[:, :, -1, :]

        active_beam_idx_list = []  # Keep track of the currently active beams.
        for beam_idx in range(visit_num):
            # if beams[beam_idx].done: continue
            # inst_idx = beam_inst_idx_map[beam_idx]  # Index of the admission associated with this beam
            # Update the beam and simultaneously determine if the current beam is completed. If not completed, it's active.
            if not beams[beam_idx].advance(word_lk[:, beam_idx, :]):
                active_beam_idx_list.append(beam_idx)

        # If there are no active beams, then all samples have been predicted.
        if not active_beam_idx_list:
            break

    # Return useful information
    all_hyp = []
    all_prob = []
    for beam_idx in range(visit_num):
        scores, tail_idxs = beams[
            beam_idx
        ].sort_scores()  # Sort each beam according to their scores and find the best generation.
        hyps = beams[beam_idx].get_hypothesis(tail_idxs[0])
        probs = beams[beam_idx].get_prob_list(tail_idxs[0])
        all_hyp += [
            hyps
        ]  # Note that only the best solution is of interest here; otherwise, the writing approach would need to be modified.
        all_prob += [probs]

    return all_hyp, all_prob, gumbel_pick_index, cross_visit_scores_numpy
