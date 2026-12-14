-- Synthetic data loaded on first boot of the dedicated demo database.
CREATE SCHEMA supportops_demo;
CREATE TABLE supportops_demo.queues (
    id integer PRIMARY KEY,
    name text NOT NULL UNIQUE
);
CREATE TABLE supportops_demo.tickets (
    id integer PRIMARY KEY,
    queue_id integer NOT NULL REFERENCES supportops_demo.queues(id),
    status text NOT NULL CHECK (status IN ('open', 'review', 'closed'))
);
INSERT INTO supportops_demo.queues VALUES (1, 'cards'), (2, 'payments'), (3, 'transfers');
INSERT INTO supportops_demo.tickets VALUES
    (1, 1, 'open'), (2, 1, 'open'), (3, 1, 'closed'),
    (4, 2, 'review'), (5, 2, 'open');
-- This credential belongs exclusively to the isolated sample database.
CREATE ROLE supportops_reader LOGIN PASSWORD 'demo-read-only';
GRANT USAGE ON SCHEMA supportops_demo TO supportops_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA supportops_demo TO supportops_reader;
