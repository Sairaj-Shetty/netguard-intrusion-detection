-- NetGuard prediction and feedback persistence.
-- Run in the Supabase SQL editor or with Supabase CLI migrations.
create extension if not exists pgcrypto;

create table if not exists public.predictions (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default now(),
    features jsonb not null,
    predicted_label text not null check (predicted_label in ('BENIGN', 'DoS', 'BruteForce', 'PortScan', 'Other')),
    confidence real not null check (confidence >= 0 and confidence <= 1),
    model_version text not null,
    source text not null check (source in ('manual_form', 'csv_upload'))
);

create table if not exists public.feedback (
    id uuid primary key default gen_random_uuid(),
    prediction_id uuid not null references public.predictions(id) on delete cascade,
    is_correct boolean not null,
    comment text,
    created_at timestamptz not null default now()
);

create index if not exists predictions_created_at_idx on public.predictions (created_at desc);
create index if not exists predictions_label_idx on public.predictions (predicted_label);
create index if not exists predictions_model_version_idx on public.predictions (model_version);
create index if not exists feedback_prediction_id_idx on public.feedback (prediction_id);

-- The Streamlit server uses the service-role key from server-side secrets.
-- Keep RLS enabled and do not create anon/public access policies for these tables.
alter table public.predictions enable row level security;
alter table public.feedback enable row level security;
